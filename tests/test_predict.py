"""Unit and smoke tests for Chemprop D-MPNN inference and dataset integrity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from predict import DEFAULT_CHECKPOINT, filter_valid_smiles, predict_smiles


def test_filter_valid_smiles() -> None:
    smiles = ["CCO", "c1ccccc1", "INVALID_XYZ", "", None]  # type: ignore[list-item]
    valid_idx, valid_smi = filter_valid_smiles(smiles)
    assert valid_idx == [0, 1]
    assert valid_smi == ["CCO", "c1ccccc1"]


def test_filter_valid_smiles_drops_invalid_valence() -> None:
    # Matches the invalid Al-valence entry filtered in training notebooks
    valid_idx, valid_smi = filter_valid_smiles(["CCO", "INVALID_SMILES"])
    assert valid_idx == [0]
    assert valid_smi == ["CCO"]


@pytest.mark.skipif(not (ROOT_DIR / DEFAULT_CHECKPOINT).exists(), reason="Model checkpoint missing")
def test_predict_smiles_checkpoint_smoke() -> None:
    ckpt = ROOT_DIR / DEFAULT_CHECKPOINT
    smiles = [
        "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",  # Penicillin G
        "CCO",
        "NOT_A_MOLECULE",
    ]
    preds = predict_smiles(smiles, checkpoint_path=ckpt, batch_size=2, num_workers=0)
    assert preds.shape == (3,)
    assert 0.0 <= preds[0] <= 1.0
    assert 0.0 <= preds[1] <= 1.0
    assert np.isnan(preds[2])


@pytest.mark.skipif(not (ROOT_DIR / DEFAULT_CHECKPOINT).exists(), reason="Model checkpoint missing")
def test_predict_smiles_all_invalid_returns_nan() -> None:
    ckpt = ROOT_DIR / DEFAULT_CHECKPOINT
    preds = predict_smiles(["INVALID_1", ""], checkpoint_path=ckpt)
    assert preds.shape == (2,)
    assert np.all(np.isnan(preds))


def test_training_datasets_schema() -> None:
    raw_path = ROOT_DIR / "EColi_trainset.csv"
    upscaled_path = ROOT_DIR / "EColi_trainset_upscaled_combined.csv"
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        assert {"smiles", "Activity"}.issubset(df_raw.columns)
        assert set(df_raw["Activity"].unique()).issubset({0, 1})
        assert len(df_raw) == 2335
    if upscaled_path.exists():
        df_up = pd.read_csv(upscaled_path)
        assert {"smiles", "Activity"}.issubset(df_up.columns)
        counts = df_up["Activity"].value_counts().to_dict()
        assert counts.get(0) == counts.get(1) == 2215


def test_top_hits_threshold_invariant() -> None:
    hits_path = ROOT_DIR / "top_6086_Ecoli_Upscaled_hits.csv"
    if not hits_path.exists():
        pytest.skip("top_6086_Ecoli_Upscaled_hits.csv missing")
    df_hits = pd.read_csv(hits_path)
    assert "canonical_smiles" in df_hits.columns
    assert "pred" in df_hits.columns
    assert len(df_hits) == 6085
    assert (df_hits["pred"] >= 0.90).all()
