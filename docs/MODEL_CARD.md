# Model Card: Chemprop D-MPNN *E. coli* Antimicrobial Classifier

## Model Details
- **Checkpoint:** `epoch=19-step=1120-v2.ckpt`
- **Framework:** Chemprop v2.2.2 + PyTorch Lightning
- **Architecture:** `MPNN` (`BondMessagePassing`, `d_h=300`, `depth=3` -> `SumAggregation` -> `BinaryClassificationFFN`, 2-layer MLP `300->300->1`, no batch norm)
- **Parameter Count:** ~318,000 trainable parameters (~3.84 MB checkpoint)
- **Task:** Binary classification of small-molecule / natural-product antibacterial activity against *Escherichia coli* (`0` = inactive, `1` = active; decision threshold `0.50` for classification, `0.90` for high-confidence hit prioritization).

## Intended Use
- **Primary Use:** High-throughput *in silico* prioritization of large natural product libraries (e.g., COCONUT) to shortlist candidate compounds for downstream ADMET filtering and wet-lab MIC assay testing against *E. coli*.
- **Out-of-Scope Use:** Not validated for direct clinical decision-making, human toxicity/efficacy prediction, or activity against other ESKAPE pathogens without retraining or multi-task fine-tuning.

## Training Data & Preprocessing
- **Base Dataset:** `EColi_trainset.csv` — `2,335` compounds (`120` active, `2,215` inactive; 1 invalid Al-valence SMILES removed -> `2,334` valid).
- **Balanced Dataset:** `EColi_trainset_upscaled_combined.csv` — `4,430` rows (`2,215` active via random oversampling with replacement, `random_state=42`, `2,215` inactive; `4,429` valid).
- **Split Used for Checkpoint:** 80% train / 10% validation / 10% test (`random`), trained for `20` epochs (`BCELoss`).

## Quantitative Evaluation
| Regime | Accuracy | ROC-AUC | AUPRC | MCC | Recall |
|---|---:|---:|---:|---:|---:|
| Imbalanced (`SCAFFOLD_BALANCED`, 40 epochs) | 0.953 | 0.797 | 0.432 | 0.396 | — |
| Imbalanced (`random` 0.4/0.3/0.3, 20 epochs) | 0.969 | 0.816 | 0.541 | 0.500 | — |
| Upscaled (`random` 0.8/0.1/0.1, 20 epochs) | 0.989 | 0.999 | 0.999 | 0.953 | 1.000 (`TP=229, FP=5, TN=210, FN=0`) |

## Limitations & Caveats
1. **Oversampling Leakage:** Because oversampling was executed on the full dataset before splitting, identical active SMILES appear across train/validation/test splits in the upscaled run. The `0.797–0.816` ROC-AUC on the imbalanced runs is a more conservative estimate of generalization to unseen molecules.
2. **Salt / Mixture Sensitivity:** Training SMILES include salt counterions (e.g., `.Cl`, `.O=S(=O)(O)O`, `.[Na+]`); screening libraries should undergo consistent salt-stripping/canonicalization.
3. **Experimental Validation Required:** Predicted hits (`top_6086_Ecoli_Upscaled_hits.csv`) are computational scores only and require *in vitro* MIC, cytotoxicity, and hemolytic validation.
