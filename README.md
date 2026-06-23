# Graph-Based ML for Novel Antimicrobial Discovery Against Bacterial AMR (*E. coli*)

> **Chemprop v2.2.2 Directed Message Passing Neural Network (D-MPNN) Pipeline for *Escherichia coli* Antibacterial Activity Prediction & Large-Scale COCONUT Natural Product Virtual Screening**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Chemprop 2.2.2](https://img.shields.io/badge/Chemprop-2.2.2-0ea5e9.svg)](https://github.com/chemprop/chemprop)
[![PyTorch](https://img.shields.io/badge/PyTorch-Lightning-EE4C2C.svg)](https://pytorch.org/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-3FB950.svg)](https://www.rdkit.org/)
[![CI / Build & Test](https://github.com/Raunak-Prakash20/Graph-based-ML-model-for-detecting-novel-antimicrobials-for-bacterial-AMR-in-E.coli/actions/workflows/ci.yml/badge.svg)](https://github.com/Raunak-Prakash20/Graph-based-ML-model-for-detecting-novel-antimicrobials-for-bacterial-AMR-in-E.coli/actions/workflows/ci.yml)
[![Target Pathogen](https://img.shields.io/badge/Target-Escherichia%20coli-purple.svg)]()

<p align="center">
  <img src="assets/workflow.gif" alt="Chemprop D-MPNN Antimicrobial Discovery Pipeline" width="100%" />
</p>

---

## Executive Summary

Antimicrobial resistance (AMR) is projected to cause up to **10 million deaths annually by 2050**, while traditional high-throughput screening of synthetic libraries has yielded few new antibiotic classes due to low stereochemical and structural complexity. Natural products (NPs) represent a privileged region of chemical space (>60% of clinically approved antibiotics are NP-derived or NP-inspired), yet experimental bioassays across hundreds of thousands of candidates are prohibitively slow and expensive.

This repository implements an end-to-end **graph-based deep learning virtual screening pipeline** built on **Chemprop v2.2.2 (D-MPNN)** to predict antibacterial growth inhibition against *Escherichia coli* and screen **715,818** natural products from the **COCONUT** database, yielding **6,085 high-confidence candidates** ($\hat{y} > 0.90$, mean $\hat{y} = 0.9733$).

---

## System Architecture & Workflow

```mermaid
flowchart TD
    subgraph Ingestion["1. Data Curation & Sanitization"]
        A["EColi_trainset.csv<br/>2,335 SMILES (120 Active, 2,215 Inactive)"] --> B["RDKit SMILES Validation<br/>2,334 Valid (1 Al-valence dropped)"]
        B --> C["Random Minority Oversampling<br/>EColi_trainset_upscaled_combined.csv<br/>4,430 Rows (2,215 : 2,215, 4,429 Valid)"]
    end

    subgraph Modeling["2. Baselines, HPO & D-MPNN Training"]
        B --> D["Model0 Baselines (ECFP4, 2048-bit)<br/>LR / Random Forest / SVM-RBF"]
        B --> E["Chemprop Imbalanced Runs<br/>Scaffold Split vs. Random Split"]
        B --> F["Ray Tune + HyperOptSearch<br/>depth, hidden_dim, ffn_layers"]
        C --> G["Chemprop D-MPNN (318K Params)<br/>BondMessagePassing -> SumAgg -> FFN"]
        G --> H["Saved Checkpoint<br/>epoch=19-step=1120-v2.ckpt"]
    end

    subgraph Screening["3. COCONUT Virtual Screening"]
        H --> I["715,818 Natural Products<br/>predicting file.csv"]
        I --> J["PyTorch Lightning Batch Inference"]
        J --> K["Top 100,000 Ranked Pool"]
        K --> L["Confidence Filter (pred > 0.90)<br/>top_6086_Ecoli_Upscaled_hits.csv<br/>6,085 Candidates"]
    end

    style Ingestion fill:#161b22,stroke:#58a6ff,color:#f0f6fc
    style Modeling fill:#161b22,stroke:#3fb950,color:#f0f6fc
    style Screening fill:#161b22,stroke:#bc8cff,color:#f0f6fc
```

For full architectural contracts, tensor dimensions, checkpoint schemas, and production hardening recommendations, see **[docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)** and **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**.

---

## Key Results & Benchmarks

### 1. *E. coli* Activity Classification Performance

| Model / Experiment | Notebook | Data & Split | Accuracy | ROC-AUC | AUPRC | MCC | Recall |
|---|---|---|---:|---:|---:|---:|---:|
| **Logistic Regression** (ECFP4, balanced) | `Model0 (1).ipynb` | 2,334 mols, 80/20 stratified | 0.960 | 0.864 | — | 0.619 | 0.62 |
| **Random Forest** (ECFP4, balanced) | `Model0 (1).ipynb` | 2,334 mols, 80/20 stratified | 0.970 | 0.872 | — | 0.603 | 0.42 |
| **SVM-RBF** (ECFP4, balanced) | `Model0 (1).ipynb` | 2,334 mols, 80/20 stratified | 0.970 | 0.874 | — | 0.621 | 0.58 |
| **Chemprop D-MPNN** (Imbalanced, Run 1) | `final_chemprop (2).ipynb` | 2,334 mols, `SCAFFOLD_BALANCED`, SumAgg, 40 ep | 0.953 | 0.797 | 0.432 | 0.396 | — |
| **Chemprop D-MPNN** (Imbalanced, Run 2) | `final_chemprop (2).ipynb` | 2,334 mols, `random` (0.4/0.3/0.3), MeanAgg + BN, 20 ep | 0.969 | 0.816 | 0.541 | 0.500 | — |
| **Chemprop D-MPNN** (Upscaled, Final) | `upscaled_stratified (2).ipynb` | 4,429 mols, `random` (0.8/0.1/0.1), SumAgg, no BN, 20 ep | **0.989** | **0.999** | **0.999** | **0.953** | **1.000** |

**Held-Out Test Confusion Matrix (`upscaled_stratified (2).ipynb`, $N = 444$):**
- **True Positives (TP):** `229` | **False Positives (FP):** `5`
- **False Negatives (FN):** `0` | **True Negatives (TN):** `210`

> **Important Methodological Note (Leakage Caveat):** In the current thesis pipeline, minority oversampling (`upscaling_the_dataset.ipynb`) was applied to the complete dataset *prior* to the 80/10/10 random split in `upscaled_stratified (2).ipynb`, allowing duplicated active compounds from the original 120 actives to span train, validation, and test partitions. Consequently, the `0.999` ROC-AUC reflects performance under pre-split oversampling rather than strict unseen-scaffold generalization (cf. `0.797` on imbalanced `SCAFFOLD_BALANCED`). See [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md#6-known-limitations--production-hardening-roadmap) for the leakage-free remediation design.

### 2. Ray Tune Hyperparameter Optimization (`hpop (2).ipynb`)
- **Search Algorithm:** `HyperOptSearch` + `FIFOScheduler` (`Ray Train v2`), minimizing `val_loss`
- **Search Space:** `depth` $\in [2,6]$, `message_hidden_dim` $\in [300, 2400]$ (step 100), `ffn_hidden_dim` $\in [300, 2400]$ (step 100), `ffn_num_layers` $\in [1,3]$
- **Best Trial Found:** `depth=2`, `message_hidden_dim=500`, `ffn_hidden_dim=2000`, `ffn_num_layers=2` (`val_loss = 0.2175` vs. `0.2497`)

---

## COCONUT Virtual Screening Results (`Predictions_upscaled.ipynb`)

Using checkpoint `epoch=19-step=1120-v2.ckpt`, **715,818** COCONUT compounds (`predicting file.csv`) were scored, top-100,000 ranked, and filtered at $\hat{y} > 0.90$ into `top_6086_Ecoli_Upscaled_hits.csv`:

- **Total High-Confidence Hits ($\hat{y} > 0.90$):** `6,085` compounds
- **Predicted Score Range:** `0.9000` – `1.0000` (mean = `0.9733`)

### Biosynthetic Pathway & Superclass Enrichment

| NP Classifier Pathway | Hit Count | Top Superclasses (Count) |
|---|---:|---|
| **Amino acids and Peptides** | 1,552 | Oligopeptides (1,170), Peptide alkaloids (373), β-lactams (266) |
| **Polyketides** | 1,465 | Polycyclic aromatic polyketides (646), Macrolides (409) |
| **Alkaloids** | 1,330 | Tyrosine alkaloids (155), Peptide alkaloids |
| **Carbohydrates** | 561 | Polyols (267), Aminosugars and aminoglycosides (178) |
| **Unclassified** | 447 | Unclassified (1,167 total superclass-unassigned across pathways) |
| **Terpenoids** | 426 | Diterpenoids (216), Sesquiterpenoids (133) |
| **Shikimates and Phenylpropanoids** | 294 | Lignans (145) |
| **Fatty acids** | 10 | — |

Representative top-scoring hits ($\hat{y} = 1.00$) include **Keyicin** (`CNP0496890.1`, polyketide anthracycline antibiotic, MW `1609.68`) and **SCH 643432** (`CNP0373579.2`, oligopeptide, MW `2028.52`), providing retrospective validation that the D-MPNN recovers genuine antibacterial natural-product scaffolds.

---

## Quickstart & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/Raunak-Prakash20/Graph-based-ML-model-for-detecting-novel-antimicrobials-for-bacterial-AMR-in-E.coli.git
cd Graph-based-ML-model-for-detecting-novel-antimicrobials-for-bacterial-AMR-in-E.coli

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Inference Using `predict.py` or Docker

**Local CLI:**

```bash
# Score individual SMILES strings
python predict.py --smiles "COc1cc(C=CC(=O)O)ccc1O" "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"

# Score a CSV library
python predict.py --input my_compounds.csv --smiles-col canonical_smiles --output scored_hits.csv --threshold 0.90

# Run unit & checkpoint smoke tests
pytest tests/ -v
```

**Docker (Reproducible Containerized Execution):**

```bash
# Build the image (excludes the 568 MB predicting file.csv via .dockerignore)
docker build -t chemprop-amr-ecoli:2.2.2 .

# Score molecules inside the container
docker run --rm -v "${PWD}:/app" chemprop-amr-ecoli:2.2.2 \
  python predict.py --smiles "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"

# Or launch JupyterLab for interactive notebook exploration on http://localhost:8888
docker compose up notebook
```

### 3. Python API Inference Snippet

```python
import torch
from lightning import pytorch as pl
from chemprop import data, featurizers, models

ckpt_path = "epoch=19-step=1120-v2.ckpt"
mpnn = models.MPNN.load_from_checkpoint(ckpt_path)

smiles = [
    "COc1cc(C=CC(=O)O)ccc1O",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",  # Penicillin G
]
test_data = [data.MoleculeDatapoint.from_smi(s) for s in smiles]
test_dset = data.MoleculeDataset(test_data, featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())
test_loader = data.build_dataloader(test_dset, shuffle=False)

with torch.inference_mode():
    trainer = pl.Trainer(logger=None, accelerator="auto", devices=1)
    preds = trainer.predict(mpnn, test_loader)
print(preds)
```

> **Note on Notebook Paths:** The `.ipynb` files in this folder were authored across Colab and Windows (`C:\Users\SAYAN\...`). Update `input_path`, `checkpoint_path`, and `test_path` to local relative paths (e.g., `EColi_trainset.csv`, `epoch=19-step=1120-v2.ckpt`) before re-running notebooks locally.

---

## Repository Layout

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                                    # GitHub Actions CI (lint, pytest, Docker build)
├── assets/
│   ├── workflow.gif                                  # Animated end-to-end pipeline overview
│   └── social_preview.png                            # 1280x640 GitHub social preview banner
├── docs/
│   ├── SYSTEM_DESIGN.md                              # Architecture, data contracts & hardening roadmap
│   └── MODEL_CARD.md                                 # Model card for epoch=19-step=1120-v2.ckpt
├── tests/
│   └── test_predict.py                               # Unit & checkpoint smoke tests
├── EColi_trainset.csv                                # Raw E. coli dataset (2,335 compounds)
├── EColi_trainset_upscaled_combined.csv              # Oversampled 1:1 dataset (4,430 rows)
├── predicting file.csv                               # COCONUT library (715,818 compounds, 568 MB)*
├── top_6086_Ecoli_Upscaled_hits.csv                  # Final 6,085 hits with pred > 0.90
├── epoch=19-step=1120-v2.ckpt                        # Trained Chemprop MPNN checkpoint (318K params)
├── predict.py                                        # CLI inference script (single SMILES or CSV)
├── Dockerfile                                        # Container build (Python 3.11 + Chemprop 2.2.2 + RDKit)
├── docker-compose.yml                                # Services for CLI inference & JupyterLab
├── .dockerignore
├── Model0 (1).ipynb                                  # ECFP4 baselines (LR, RF, SVM)
├── upscaling_the_dataset.ipynb                       # Minority oversampling script
├── final_chemprop (2).ipynb                          # Imbalanced D-MPNN experiments (Scaffold & Random)
├── hpop (2).ipynb                                    # Ray Tune + HyperOptSearch tuning
├── upscaled_stratified (2).ipynb                     # Final D-MPNN training & confusion matrix
├── Predictions_upscaled.ipynb                        # 715K COCONUT screening & hit extraction
├── My thesis_pdf.pdf                                 # Full MSc thesis dissertation
├── .gitignore
├── requirements.txt
└── README.md
```

*\*Note: `predicting file.csv` (568 MB) exceeds GitHub's 100 MB standard file limit and is ignored by `.gitignore` (use Git LFS or external storage if tracking).*

---

## References

1. Heid, E. et al. (2023). *Chemprop: A Machine Learning Package for Chemical Property Prediction*. J. Chem. Inf. Model., 64(1), 9–17.
2. Yang, K. et al. (2019). *Analyzing Learned Molecular Representations for Property Prediction*. J. Chem. Inf. Model., 59(8), 3370–3388.
3. Stokes, J. M. et al. (2020). *A Deep Learning Approach to Antibiotic Discovery*. Cell, 180(4), 688–702.
4. Sorokina, M. et al. (2021). *COCONUT online: Collection of Open Natural Products database*. J. Cheminform., 13(1), 2.
5. Murray, C. J. L. et al. (2022). *Global burden of bacterial antimicrobial resistance in 2019: a systematic analysis*. The Lancet, 399(10325), 629–655.
