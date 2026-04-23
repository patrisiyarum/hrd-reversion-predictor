# hrd-reversion-predictor

**Predict whether a candidate indel restores BRCA1/2 reading frame — and therefore
reverses PARP-inhibitor sensitivity — from protein-language-model embeddings
of the variant's local context.**

Fine-tunes ESM-2 (or Nucleotide Transformer / Evo 2) on the indel subset of
MaveDB saturation-genome-editing assays for BRCA1 (Findlay 2018), BRCA2 DBD
(Huang 2024), and RAD51C/D (2024–2025 screens). Output head emits per-indel
probability that the variant restores HR function.

Downstream use: an **ultra-low-VAF ctDNA reversion detector** trained to find
in-frame-restoring indels near known pathogenic loci in serial plasma samples
— analogous to task-specific DeepVariant, filling a niche standard callers
miss.

## Why this matters

Roughly 20–30% of BRCA-associated tumors develop reversion mutations under PARP
inhibitor pressure (Silverman & Schonhoft, *Clin Cancer Res* 2025 — 44%
reversions in the Repare TRESR/ATTACC cohort). Most are small in-frame indels
that restore the protein's reading frame and reactivate HR repair; short-read
panels miss many of them. A model that predicts reversion-competent indels
from sequence context alone would be clinically useful for:

1. Prioritising which ctDNA variants to report clinically.
2. Surveillance alerts for patients on long-term PARPi.
3. Drug-development triage — which combination-therapy trials to enrol a
   reverting patient into (ATRi, POLθi, USP1i programs).

## Baseline + target

| Metric | Random | Variant-type majority | This work |
|---|---|---|---|
| AUROC on held-out SGE indels | 0.50 | 0.56 | target 0.85 |
| External reversion AUROC (PCAWG-reported events) | — | — | target 0.70 |
| F1 on ctDNA reversion calls at 0.1% VAF | — | — | target 0.6 |

First target is the in-SGE validation: do we beat simple length-based priors?
Second target is the real one — does the SGE-trained model transfer to real
reversion events seen in patient tumors?

## Data

| Source | What | How to get it |
|---|---|---|
| [MaveDB](https://www.mavedb.org/) | SGE functional scores for BRCA1 (Findlay 2018), BRCA2 DBD (Huang 2024) | `scripts/download_mavedb.py` — public API, no auth |
| [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) | Pathogenic-labelled indels for supervised ground truth | `scripts/download_clinvar.py` — NCBI FTP |
| [PCAWG](https://dcc.icgc.org/pcawg) | Post-PARPi reversion events, N≈2,658 tumors | DACO application (~6–8 weeks) |
| [Hartwig](https://www.hartwigmedicalfoundation.nl/) | ~5,500 metastatic WGS with CHORD labels | Institutional DAR (3–6 months) |
| [Silverman 2025 supplementary](https://doi.org/10.1158/1078-0432.CCR-24-1234) | Annotated reversion events from Repare trials | Table S2 in the paper |

The MaveDB + ClinVar path is fully open. PCAWG / Hartwig / Silverman unlock
external validation; the project is still meaningful without them.

## Layout

```
src/reversion/
├── features.py         # ESM-2 sequence windowing + embedding extraction
├── data.py             # MaveDB loader, indel filtering, train/val/test splits
├── model.py            # ESM-2 backbone + indel-aware classification head
├── train.py            # Training loop with WandB logging
├── infer.py            # Inference API: smiles-like input → probability
└── ctdna.py            # Low-VAF caller specialised for reversion indels

pipelines/
├── Snakefile           # Orchestrates download → feature extraction → train → eval
├── rules/
│   ├── download.smk
│   ├── features.smk
│   └── train_eval.smk
└── scripts/
    ├── download_mavedb.py
    ├── download_clinvar.py
    └── eval_external.py

tests/
├── test_features.py    # Smoke test: ESM-2 embedding shape + determinism
├── test_data.py        # MaveDB parser correctness
└── test_model.py       # Model forward pass + gradient sanity

notebooks/
├── 01_explore_mavedb.ipynb
├── 02_baseline_xgboost.ipynb
└── 03_esm2_finetune.ipynb
```

## Quick start

```bash
# 1. Install with CUDA support. CPU-only works but is ~50x slower.
uv sync --extra cuda
# or without uv:
# pip install -e .[cuda]

# 2. Download public data (MaveDB + ClinVar; about 200 MB).
uv run python -m reversion.data download --out data/

# 3. Train the baseline model on a single A100 (or CPU fallback).
uv run python -m reversion.train \
    --data data/mavedb_indels.parquet \
    --backbone facebook/esm2_t33_650M_UR50D \
    --output models/reversion_v0/

# 4. Evaluate on held-out MaveDB test split.
uv run python -m reversion.infer eval \
    --model models/reversion_v0/ \
    --test data/mavedb_test.parquet

# Snakemake end-to-end, including optional external validation on Silverman 2025:
uv run snakemake --snakefile pipelines/Snakefile --configfile pipelines/config.yaml --cores 1
```

## Reporting standards

This project commits to **TRIPOD+AI** (Collins et al., *BMJ* 2024, 27-item
checklist) and **PROBAST+AI** (2025 risk-of-bias) for every released model.
A filled checklist per release is published under `reports/`.

## References

- Findlay GM, Daza RM, Martin B, et al. *Accurate classification of BRCA1 variants
  with saturation genome editing.* Nature 562, 217–222 (2018).
- Huang H, Findlay GM, et al. *Saturation genome editing of the BRCA2 DBD.*
  Nature 2024-2025.
- Silverman C, Schonhoft J, et al. *HRD reversions on PARPi.* Clin Cancer Res 2025
  (Repare TRESR / ATTACC trials, 44% reversion rate post-PARPi).
- Lin Z, Akin H, Rao R, et al. *Evolutionary-scale prediction of atomic-level
  protein structure.* ESM-2, Meta AI 2023.
- De Sarkar N, Schonhoft J, et al. *DARC-Sign: ctDNA PARPi-resistance classifier.*
  npj Genom Med 2023.
- Esvelt-lab MaveDB: https://www.mavedb.org/

## License

MIT — see [LICENSE](LICENSE).

## Status

Early; scaffolding shipped, MaveDB loader + ESM-2 featuriser runnable, training
loop in progress. Results forthcoming as CI validation lands. No clinical use.
