"""Unit tests for MaveDB loader + stratified splitter."""

from __future__ import annotations

import pandas as pd
import pytest

from reversion.data import stratified_split


def _synth_df(n: int = 200) -> pd.DataFrame:
    # Tiny synthetic fixture: three genes x two labels with even counts.
    rows = []
    for gene in ["BRCA1", "BRCA2", "PALB2"]:
        for label in (0, 1):
            for i in range(n // 6):
                rows.append({
                    "gene": gene,
                    "label_lof": label,
                    "hgvs_pro": f"p.X{i}delins",
                    "score": -2.0 if label else 0.5,
                })
    return pd.DataFrame(rows)


def test_split_proportions_approx_match_input():
    df = _synth_df(n=300)
    split = stratified_split(df, seed=0, val_frac=0.1, test_frac=0.15)
    total = len(split.train) + len(split.val) + len(split.test)
    assert total == len(df)
    assert 0.10 <= len(split.val) / total <= 0.15
    assert 0.10 <= len(split.test) / total <= 0.20


def test_split_preserves_every_gene_in_train():
    df = _synth_df(n=300)
    split = stratified_split(df, seed=0)
    # Every gene appears in the train split — we don't leak a whole gene into test.
    assert set(split.train["gene"].unique()) == {"BRCA1", "BRCA2", "PALB2"}


def test_stratification_preserves_label_mix():
    df = _synth_df(n=300)
    split = stratified_split(df, seed=0)
    # Label balance should be roughly preserved in each partition (no all-LOF test).
    assert 0.3 <= split.train["label_lof"].mean() <= 0.7
    assert 0.3 <= split.val["label_lof"].mean() <= 0.7
    assert 0.3 <= split.test["label_lof"].mean() <= 0.7
