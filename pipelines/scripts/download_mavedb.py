"""Fetch MaveDB SGE scoresets for BRCA1/BRCA2 and emit a single parquet.

MaveDB's REST API exposes each scoreset as /api/v1/scoresets/<urn>/scores.csv
plus metadata at /api/v1/scoresets/<urn>/. We pull every scoreset named in
the Snakemake config, filter to indels, join on the canonical UniProt
sequence (resolved via UniProt API), and emit the combined indel-only frame.

Failures are logged loudly but don't tank the whole pipeline — a scoreset
being temporarily unavailable shouldn't prevent the training run.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

MAVEDB_API = "https://api.mavedb.org/api/v1"
UNIPROT_SEQ = {
    "BRCA1": "https://rest.uniprot.org/uniprotkb/P38398.fasta",
    "BRCA2": "https://rest.uniprot.org/uniprotkb/P51587.fasta",
    "PALB2": "https://rest.uniprot.org/uniprotkb/Q86YC2.fasta",
    "RAD51C": "https://rest.uniprot.org/uniprotkb/O43502.fasta",
    "RAD51D": "https://rest.uniprot.org/uniprotkb/O75771.fasta",
}


def fetch_scoreset(urn: str) -> pd.DataFrame:
    r = requests.get(f"{MAVEDB_API}/scoresets/{urn}/scores", timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def fetch_uniprot_sequence(gene: str) -> str:
    url = UNIPROT_SEQ[gene]
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return "".join(line.strip() for line in r.text.splitlines() if not line.startswith(">"))


def parse_hgvs_indel(hgvs_pro: str) -> dict[str, object]:
    """Decode MaveDB's hgvs_pro tokens into (position, kind, inserted, deleted_n).

    Handles:
        p.Arg1699_Lys1702delinsGly       → delins with inserted=G, deleted_n=4
        p.Arg1699_Lys1702del             → del with deleted_n=4
        p.Arg1699_Lys1702insAlaGly       → ins with inserted=AG
        p.Thr37fs                        → framshift, treat as deletion of 1+
    Returns a dict with position, indel_kind, inserted, deleted_n.
    Non-indel tokens return indel_kind='other' and are filtered upstream.
    """
    import re

    # This is a deliberate first-cut parser — MaveDB has many edge cases
    # (synonymous, extension, uncertain). A production version should use
    # hgvs-python. For the training signal we need, the common patterns below
    # cover the vast majority of indel records.
    s = hgvs_pro.strip()
    if s.startswith("p."):
        s = s[2:]

    m_fs = re.match(r"^([A-Z][a-z]{2})(\d+)fs", s)
    if m_fs:
        return {
            "position": int(m_fs.group(2)),
            "indel_kind": "del",
            "inserted": "",
            "deleted_n": 1,
        }

    m_range = re.match(
        r"^([A-Z][a-z]{2})(\d+)(?:_([A-Z][a-z]{2})(\d+))?(del|delins|ins)([A-Za-z]*)$",
        s,
    )
    if m_range:
        start = int(m_range.group(2))
        end = int(m_range.group(4) or m_range.group(2))
        kind = m_range.group(5)
        ins_aa = _three_letter_to_one(m_range.group(6) or "")
        deleted_n = 0 if kind == "ins" else (end - start + 1)
        return {
            "position": start,
            "indel_kind": kind,
            "inserted": ins_aa,
            "deleted_n": deleted_n,
        }

    return {"position": 0, "indel_kind": "other", "inserted": "", "deleted_n": 0}


_THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}


def _three_letter_to_one(seq: str) -> str:
    out = []
    for i in range(0, len(seq), 3):
        tri = seq[i : i + 3]
        if len(tri) < 3:
            break
        out.append(_THREE_TO_ONE.get(tri, "X"))
    return "".join(out)


def main() -> None:
    sm = globals().get("snakemake")
    logging.basicConfig(level=logging.INFO)
    if sm is None:
        raise SystemExit("run via snakemake")

    scoresets = sm.config["scoresets"]
    out_path = Path(sm.output.scoresets)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    combined: list[pd.DataFrame] = []
    for key, urn in scoresets.items():
        gene = key.split("_", 1)[0]
        try:
            df = fetch_scoreset(urn)
        except Exception as exc:  # noqa: BLE001
            logger.warning("scoreset %s (%s) unavailable: %s", key, urn, exc)
            continue

        seq = fetch_uniprot_sequence(gene)
        df["gene"] = gene
        df["wildtype"] = seq
        parsed = df["hgvs_pro"].apply(parse_hgvs_indel).apply(pd.Series)
        df = pd.concat([df.reset_index(drop=True), parsed.reset_index(drop=True)], axis=1)
        df = df[df["indel_kind"].isin(["ins", "del", "delins"])]
        logger.info("%s: %d indel rows after filter", key, len(df))
        combined.append(df)

    if not combined:
        raise RuntimeError("no scoresets loaded — aborting")

    merged = pd.concat(combined, ignore_index=True)
    merged.to_parquet(out_path, index=False)
    logger.info("wrote %d rows to %s", len(merged), out_path)


if __name__ == "__main__":
    main()
