"""Smoke tests for the feature pipeline — don't require a GPU or real ESM-2 weights."""

from __future__ import annotations

import pytest

from reversion.features import IndelContext, window_protein_context


WT = "M" + "A" * 100 + "PQRSTVWY" + "A" * 100 + "X"


def test_window_insertion_applies_insertion():
    ctx = IndelContext(
        gene="BRCA1", wildtype=WT, position=105, indel_kind="ins", inserted="KK",
    )
    wt_w, mt_w = window_protein_context(ctx, window=10)
    assert len(wt_w) <= 21
    assert "KK" in mt_w


def test_window_deletion_shortens():
    ctx = IndelContext(
        gene="BRCA1", wildtype=WT, position=105, indel_kind="del", deleted_n=4,
    )
    wt_w, mt_w = window_protein_context(ctx, window=10)
    assert len(mt_w) < len(wt_w)


def test_window_delins_combines():
    ctx = IndelContext(
        gene="BRCA1", wildtype=WT, position=105, indel_kind="delins",
        deleted_n=3, inserted="QQ",
    )
    _wt, mt_w = window_protein_context(ctx, window=10)
    assert "QQ" in mt_w


def test_out_of_bounds_rejects():
    ctx = IndelContext(
        gene="BRCA1", wildtype=WT, position=99999, indel_kind="ins", inserted="A",
    )
    with pytest.raises(ValueError):
        window_protein_context(ctx)
