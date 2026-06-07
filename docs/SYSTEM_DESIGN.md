# System Design & Engineering Architecture

**Project:** Graph-Based ML Model for Detecting Novel Antimicrobials Against Bacterial AMR (*E. coli*)  
**Core Engine:** Chemprop v2.2.2 (`BondMessagePassing` + `BinaryClassificationFFN`) + PyTorch Lightning + RDKit + Ray Tune

---

## 1. System Boundaries & Subsystems

The system is decomposed into four decoupled stages spanning curation, optimization, training, and large-scale virtual screening:

```mermaid
flowchart LR
    subgraph S1["Subsystem 1: Data & Curation"]
        RAW["EColi_trainset.csv<br/>(2,335 SMILES)"] --> VAL["RDKit Sanitizer<br/>Chem.MolFromSmiles"]
        VAL --> BAL["Oversampler<br/>replace=True, seed=42"]
        BAL --> UPS["EColi_trainset_upscaled_combined.csv<br/>(4,430 rows, 4,429 valid)"]
    end

    subgraph S2["Subsystem 2: Feature & Graph Engine"]
        UPS --> MG["SimpleMoleculeMolGraphFeaturizer<br/>Atom (72-d) + Bond (14-d)"]
        VAL --> ECFP["Morgan ECFP4 (2048-bit)<br/>Baseline Branch"]
    end

    subgraph S3["Subsystem 3: Model & HPO Engine"]
        MG --> HPO["Ray Tune + HyperOptSearch<br/>FIFOScheduler"]
        MG --> MPNN["Chemprop MPNN<br/>318K Params, BCELoss"]
        MPNN --> CKPT["epoch=19-step=1120-v2.ckpt"]
    end

    subgraph S4["Subsystem 4: Screening Engine"]
        LIB["COCONUT Library<br/>predicting file.csv (715,818)"] --> INF["PyTorch Inference Mode<br/>batch dataloader"]
        CKPT --> INF
        INF --> RANK["Sort Desc -> Top 100k -> Filter > 0.90"]
        RANK --> OUT["top_6086_Ecoli_Upscaled_hits.csv<br/>(6,085 candidates)"]
    end
```

---

## 2. Data & Artifact Contracts

### 2.1 Training Input Schema (`EColi_trainset.csv` & `EColi_trainset_upscaled_combined.csv`)

| Column | Type | Constraints / Domain | Description |
|---|---|---|---|
| `smiles` | `string` | Validated via `Chem.MolFromSmiles(smi) is not None` | Molecular structure in SMILES format |
| `Activity` | `int` | Binary $\in \{0, 1\}$ | `1` = experimentally active against *E. coli*; `0` = inactive |

**Observed Dataset Statistics:**
- Raw (`EColi_trainset.csv`): `2,335` rows (`120` active / `5.1%`, `2,215` inactive / `94.9%`, ratio `1:18.46`).
- Sanitization drop: **1 compound** fails RDKit parsing (`Explicit valence for atom # 16 Al, 6, is greater than permitted`), leaving `2,334` valid molecules.
- Upscaled (`EColi_trainset_upscaled_combined.csv`): `4,430` rows (`2,215` active, `2,215` inactive; `4,429` valid after dropping the same invalid Al-containing SMILES if present or maintaining 4,429 clean entries).

### 2.2 Screening Input Schema (`predicting file.csv`)
- **Row count:** `715,818` COCONUT natural products (`567.96 MB`).
- **Columns (40):** `id`, `identifier` (e.g., `CNP0393434.0`), `canonical_smiles`, `standard_inchi`, `standard_inchi_key`, `name`, `iupac_name`, `annotation_level`, `total_atom_count`, `heavy_atom_count`, `molecular_weight`, `exact_molecular_weight`, `molecular_formula`, `alogp`, `topological_polar_surface_area`, `rotatable_bond_count`, H-bond donors/acceptors, `lipinski_rule_of_five_violations`, `aromatic_rings_count`, `qed_drug_likeliness`, `formal_charge`, `fractioncsp3`, `number_of_minimal_rings`, `van_der_walls_volume`, sugar flags, `murcko_framework`, `np_likeness`, ClassyFire fields, and `np_classifier_pathway` / `np_classifier_superclass` / `np_classifier_class` / `np_classifier_is_glycoside`.

### 2.3 Screening Output Schema (`top_6086_Ecoli_Upscaled_hits.csv`)
- **Row count:** `6,085` rows (`pred > 0.90`).
- **Columns (41):** All 40 input columns + `pred` (`float` $\in [0.9000, 1.0000]$, mean `0.9733`).

---

## 3. Neural Architecture Specification (Chemprop D-MPNN)

The production checkpoint (`epoch=19-step=1120-v2.ckpt`) instantiates a `chemprop.models.MPNN` module with **318 K trainable parameters (~1 MB)** across three stages:

### 3.1 Graph Construction & Directed Message Passing (`BondMessagePassing`, 227 K params)
Each molecule is converted by `SimpleMoleculeMolGraphFeaturizer` into a directed graph $G = (V, E)$ where each undirected covalent bond is represented by two directed edges $v \to w$ and $w \to v$:

1. **Initialization:**
   $$h^{(0)}_{vw} = \text{ReLU}\!\left(W_i \cdot \text{cat}(x_v, e_{vw})\right), \quad W_i \in \mathbb{R}^{300 \times 86}$$
2. **Directed Message Updates ($T = 3$ steps, `depth=3` default):**
   $$m^{(t)}_{vw} = \sum_{u \in N(v) \setminus \{w\}} h^{(t-1)}_{uv}$$
   $$h^{(t)}_{vw} = \text{ReLU}\!\left(W_h \cdot m^{(t)}_{vw} + h^{(0)}_{vw}\right), \quad W_h \in \mathbb{R}^{300 \times 300}$$
   *(Excluding reverse edge $w \to v$ eliminates immediate two-step message backtracking / tottering.)*
3. **Atom Readout:**
   $$h_v = \text{ReLU}\!\left(W_o \cdot \text{cat}\!\left(x_v, \sum_{u \in N(v)} h^{(T)}_{uv}\right)\right), \quad W_o \in \mathbb{R}^{300 \times 372}$$

### 3.2 Graph Aggregation & Classification Head
- **Readout Aggregation:** `SumAggregation` ($h_{\text{mol}} = \sum_{v \in V} h_v \in \mathbb{R}^{300}$), with `batch_norm=False` (`Identity`).
- **Predictor (`BinaryClassificationFFN`, 90.6 K params):**
  - Layer 1: `Linear(300, 300, bias=True)` $\to$ `ReLU()` $\to$ `Dropout(p=0.0)`
  - Layer 2: `Linear(300, 1, bias=True)` $\to$ Sigmoid output transform $\hat{y} \in (0, 1)$
- **Loss & Optimization:** `BCELoss(task_weights=[[1.0]])`, `max_epochs=20`, trained on CPU via PyTorch Lightning (`Trainer(accelerator="cpu", devices=1)`).

---

## 4. End-to-End Inference Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Caller as Predictions_upscaled.ipynb
    participant CP as MPNN.load_from_checkpoint
    participant Feat as SimpleMoleculeMolGraphFeaturizer
    participant DL as Chemprop DataLoader
    participant PL as Lightning Trainer (inference_mode)
    participant CSV as top_6086_Ecoli_Upscaled_hits.csv

    Caller->>CP: Load epoch=19-step=1120-v2.ckpt
    Caller->>Caller: Read predicting file.csv (715,818 SMILES)
    Caller->>Feat: MoleculeDatapoint.from_smi(smi)
    Feat-->>DL: MoleculeDataset -> batches
    Caller->>PL: trainer.predict(mpnn, test_loader)
    PL-->>Caller: Continuous probabilities pred in (0, 1)
    Caller->>Caller: Sort descending -> top 100,000
    Caller->>CSV: Filter pred > 0.90 -> export 6,085 hits
```

---

## 5. Hyperparameter Optimization Architecture (`hpop (2).ipynb`)

Hyperparameter search uses **Ray Tune + Ray Train v2** (`RAY_TRAIN_V2_ENABLED=1` for Ray `2.54.0` compatibility):
- **Pattern:** `tune.Tuner(train_driver_fn)` wrapping a `TorchTrainer` with `RayDDPStrategy` and `RayLightningEnvironment`.
- **Search Algorithm:** `HyperOptSearch(n_initial_points=1, random_state_seed=42)` + `FIFOScheduler`, minimizing `val_loss`.
- **Note:** HPO (`hpop (2).ipynb`) ran 2 exploratory trials on the imbalanced dataset (`depth=2, message_hidden_dim=500, ffn_hidden_dim=2000, ffn_num_layers=2` achieved `val_loss=0.2175`), whereas `upscaled_stratified (2).ipynb` used Chemprop's default 318 K-parameter architecture (`d_h=300, depth=3`).

---

## 6. Known Limitations & Production Hardening Roadmap

| # | Current Observation / Gap | Technical Root Cause | Recommended Engineering Fix |
|---|---|---|---|
| **1** | **Train/Test Data Leakage in Oversampled Run** | `upscaling_the_dataset.ipynb` oversamples all 120 actives *before* `make_split_indices("random", (0.8, 0.1, 0.1))` in `upscaled_stratified (2).ipynb`. | **Split first** (on unique Bemis–Murcko scaffolds or molecules), then oversample **only `train_data`**—or replace oversampling with weighted BCE loss (`pos_weight = 2215/120 ≈ 18.46`). |
| **2** | **Computed `StratifiedKFold` Indices Unused** | `upscaled_stratified (2).ipynb` computes `k_train_indices` / `k_test_indices` (5 folds) in cell 18, but builds dataloaders from `train_data[0]` (the 80/10/10 random split). | Iterate over all 5 folds in a training loop and ensemble the 5 checkpoints (`models.MPNN` ensemble averaging) for calibrated predictions and uncertainty estimation. |
| **3** | **Scaffold Split Warning on 208 Molecules** | `SCAFFOLD_BALANCED` emits `NoMatchingScaffold` for acyclic / salt / inorganic-containing molecules (`astartes`). | Strip counterions/salts (`.Cl`, `.O=S(=O)(O)O`, `.[Na+]`) during RDKit standardization so parent drug scaffolds cluster cleanly. |
| **4** | **Inference Error Handling & Throughput** | `Predictions_upscaled.ipynb` calls `from_smi` without filtering invalid SMILES prior to dataset creation; runs on CPU with `num_workers=0`. | Pre-validate SMILES with RDKit (preserving row indices), enable `accelerator="gpu"` when CUDA is available, and stream large libraries in chunks (already prototyped in the 8-part split). |
| **5** | **Post-Screening Drug-Likeness & Toxicity Triage** | Filtering relies purely on $\hat{y} > 0.90$; top hits include high-MW peptides (>2,500 Da) and reactive motifs. | Add deterministic RDKit post-filters: PAINS / Brenk structural alerts, QED, SA score, Tanimoto novelty check ($T_c < 0.7$ vs. known antibiotics in `EColi_trainset.csv`), and experimental MIC assay validation. |
