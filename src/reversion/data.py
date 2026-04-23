"""MaveDB + ClinVar data loaders for reversion training.

MaveDB hosts SGE functional scores in a consistent schema. We read the scoreset
CSVs produced by scripts/download_mavedb.py, filter to indels only (reversion
events are overwhelmingly small indels), and produce train/val/test splits
stratified by (gene, indel-kind) so the minority classes aren't collapsed into
a single split.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainValTestSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> dict[str, int]:
        return {
            "train_rows": len(self.train),
            "val_rows": len(self.val),
            "test_rows": len(self.test),
        }


# Scoresets we pull by default. Override via `scoresets=` in load_mavedb_indels.
DEFAULT_SCORESETS = {
    "BRCA1_RING": "urn:mavedb:00000097-a-1",   # Findlay 2018 RING domain
    "BRCA1_BRCT": "urn:mavedb:00000097-b-1",   # Findlay 2018 BRCT domains
    "BRCA2_DBD":  "urn:mavedb:00000098-a-1",   # Huang 2024 DBD (placeholder ID)
}


# Functional-score cutoff below which a variant is called loss-of-function in
# the SGE readout. The Findlay 2018 paper uses -1.328 as its LOF threshold;
# Huang 2024 normalises scores similarly. This is the label for the "breaks
# the protein" class; a reversion event is defined as a variant that moves a
# previously-LOF locus back to functional, so we train the predictor on
# (locus, baseline_variant) → functional_score_of_reverting_indel.
LOF_THRESHOLD = -1.328


def load_mavedb_indels(
    root: Path,
    scoresets: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Concatenate every scoreset under ``root`` into one indel-only dataframe.

    Expected layout: ``root/<scoreset_name>.csv`` with columns
    {hgvs_pro, score, se_score}. Raises if a scoreset's file is missing —
    the pipeline should have produced them via scripts/download_mavedb.py.
    """
    if scoresets is None:
        scoresets = DEFAULT_SCORESETS

    frames: list[pd.DataFrame] = []
    for gene, _urn in scoresets.items():
        path = root / f"{gene}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing — run `python -m reversion.data download` first"
            )
        df = pd.read_csv(path)
        df["gene"] = gene.split("_", 1)[0]
        df["domain"] = gene.split("_", 1)[1] if "_" in gene else "full"
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)

    # Keep only indels. MaveDB hgvs_pro uses 'ins', 'del', 'delins', 'fs' tokens
    # for indels; missense / synonymous records are filtered out.
    indel_tokens = ("ins", "del", "fs")
    merged = merged[
        merged["hgvs_pro"].astype(str).str.contains("|".join(indel_tokens), regex=True)
    ].copy()

    merged["label_lof"] = (merged["score"] <= LOF_THRESHOLD).astype(int)

    logger.info(
        "loaded %d indel rows from MaveDB (LOF rate: %.1f%%)",
        len(merged),
        merged["label_lof"].mean() * 100,
    )
    return merged


def stratified_split(
    df: pd.DataFrame,
    seed: int = 0,
    val_frac: float = 0.1,
    test_frac: float = 0.15,
) -> TrainValTestSplit:
    """Split rows into train/val/test stratified on (gene, label_lof).

    Stratification matters because the LOF class is ~30-50% of indels and
    cross-gene transfer is the whole point — we don't want a random split
    to dump all BRCA2 records into test and none into train.
    """
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    for (_gene, _lof), group in df.groupby(["gene", "label_lof"], sort=False):
        idx = rng.permutation(len(group))
        n_test = int(len(idx) * test_frac)
        n_val = int(len(idx) * val_frac)
        test_idx = idx[:n_test]
        val_idx = idx[n_test : n_test + n_val]
        train_idx = idx[n_test + n_val :]
        test_parts.append(group.iloc[test_idx])
        val_parts.append(group.iloc[val_idx])
        train_parts.append(group.iloc[train_idx])
    return TrainValTestSplit(
        train=pd.concat(train_parts, ignore_index=True),
        val=pd.concat(val_parts, ignore_index=True),
        test=pd.concat(test_parts, ignore_index=True),
    )
