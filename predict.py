"""CLI inference entrypoint for E. coli antimicrobial activity prediction using Chemprop 2.2.2."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chemprop import data, featurizers, models
from lightning import pytorch as pl
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_CHECKPOINT = Path("epoch=19-step=1120-v2.ckpt")


def filter_valid_smiles(smiles_list: list[str]) -> tuple[list[int], list[str]]:
    """Return indices and SMILES strings that pass RDKit sanitization."""
    valid_indices: list[int] = []
    valid_smiles: list[str] = []
    for idx, smi in enumerate(smiles_list):
        if isinstance(smi, str) and smi.strip() and Chem.MolFromSmiles(smi) is not None:
            valid_indices.append(idx)
            valid_smiles.append(smi)
    return valid_indices, valid_smiles


def predict_smiles(
    smiles_list: list[str],
    checkpoint_path: Path,
    batch_size: int = 64,
    num_workers: int = 0,
) -> np.ndarray:
    """Score SMILES strings with a trained Chemprop MPNN checkpoint; invalid SMILES return NaN."""
    scores = np.full(len(smiles_list), np.nan, dtype=float)
    valid_indices, valid_smiles = filter_valid_smiles(smiles_list)
    if not valid_smiles:
        return scores

    mpnn = models.MPNN.load_from_checkpoint(checkpoint_path, map_location="cpu")
    mpnn.eval()

    datapoints = [data.MoleculeDatapoint.from_smi(smi) for smi in valid_smiles]
    dataset = data.MoleculeDataset(datapoints, featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())
    loader = data.build_dataloader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    with torch.inference_mode():
        trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator="auto", devices=1)
        batch_preds = trainer.predict(mpnn, loader)

    flat_preds = np.concatenate([p.detach().cpu().numpy() for p in batch_preds], axis=0).ravel()
    for idx, pred in zip(valid_indices, flat_preds):
        scores[idx] = float(pred)
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict E. coli antimicrobial activity probabilities using Chemprop D-MPNN."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to Chemprop .ckpt file (default: epoch=19-step=1120-v2.ckpt).",
    )
    parser.add_argument(
        "--smiles",
        nargs="+",
        help="One or more SMILES strings to score directly.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input CSV file containing a SMILES column.",
    )
    parser.add_argument(
        "--smiles-col",
        default="canonical_smiles",
        help="Name of the SMILES column in --input CSV (default: canonical_smiles).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predictions.csv"),
        help="Output CSV path when using --input (default: predictions.csv).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Binary classification threshold on predicted probability (default: 0.5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference dataloader batch size (default: 64).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Dataloader worker count (default: 0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    if args.smiles:
        preds = predict_smiles(args.smiles, args.checkpoint, args.batch_size, args.num_workers)
        out_df = pd.DataFrame(
            {
                "smiles": args.smiles,
                "pred": preds,
                "pred_active": [int(p >= args.threshold) if not np.isnan(p) else -1 for p in preds],
            }
        )
        print(out_df.to_string(index=False))
        return

    if args.input:
        df = pd.read_csv(args.input)
        if args.smiles_col not in df.columns:
            raise ValueError(f"Column '{args.smiles_col}' not found in {args.input}. Available: {list(df.columns)}")
        preds = predict_smiles(df[args.smiles_col].tolist(), args.checkpoint, args.batch_size, args.num_workers)
        df["pred"] = preds
        df["pred_active"] = np.where(np.isnan(preds), -1, (preds >= args.threshold).astype(int))
        df.to_csv(args.output, index=False)
        valid_count = int((~np.isnan(preds)).sum())
        active_count = int((df["pred_active"] == 1).sum())
        print(f"Scored {valid_count}/{len(df)} valid molecules -> {args.output} ({active_count} active >= {args.threshold})")
        return

    raise SystemExit("Provide either --smiles <SMILES...> or --input <file.csv>. Run with --help for usage.")


if __name__ == "__main__":
    main()
