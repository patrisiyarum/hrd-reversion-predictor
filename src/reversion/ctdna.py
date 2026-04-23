"""Low-VAF ctDNA reversion caller.

Specialised for finding small in-frame-restoring indels near known pathogenic
loci in plasma sequencing. Standard variant callers (DeepVariant, GATK Mutect2)
filter aggressively at low VAF because sequencing noise dominates; this caller
is tuned for a narrow question:

    Given a known pathogenic BRCA1/2 locus and a stream of ctDNA reads, is
    there a low-VAF indel within a 20bp window that restores the reading
    frame?

We model it as a two-step pipeline:
    1. `local_realignment`: gather reads covering the locus, realign them
       using `minimap2 --cs=long --asm5` against the reference window with
       and without candidate indels. Emit candidate indel calls with
       supporting-read counts at any VAF.
    2. `reversion_score`: pass each candidate through the ReversionModel
       to predict P(restores reading frame), combine with variant-allele
       frequency + model confidence into a final reversion score.

The model's novelty is the combination of an ML in-frame classifier with a
VAF-aware prior — regular callers have neither the biological signal nor
the low-VAF tuning.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reversion.features import IndelContext
from reversion.infer import predict_one, load

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CtdnaCandidate:
    gene: str
    pathogenic_locus: int       # 1-indexed residue of the germline pathogenic variant
    observed_pos: int            # 1-indexed residue of the candidate indel
    indel_kind: str
    inserted: str
    deleted_n: int
    supporting_reads: int        # reads carrying this indel
    total_reads_at_locus: int    # total coverage at this position
    @property
    def vaf(self) -> float:
        return self.supporting_reads / max(self.total_reads_at_locus, 1)


@dataclass(frozen=True)
class CtdnaReversionCall:
    candidate: CtdnaCandidate
    restores_probability: float
    reversion_score: float
    confidence: str


def score_candidate(
    model,
    tokenizer,
    wildtype: str,
    candidate: CtdnaCandidate,
    vaf_prior_strength: float = 3.0,
) -> CtdnaReversionCall:
    """Combine in-frame-restoring probability with a VAF-aware prior.

    The intuition: at VAF < 0.1% the absolute evidence is weak, so the
    posterior cares more about the ML model's structural prediction. At
    VAF > 5% the read-level evidence is strong on its own. We blend with
    a logistic VAF weight so neither signal fully dominates.
    """
    ctx = IndelContext(
        gene=candidate.gene,
        wildtype=wildtype,
        position=candidate.observed_pos,
        indel_kind=candidate.indel_kind,
        inserted=candidate.inserted,
        deleted_n=candidate.deleted_n,
    )
    pred = predict_one(model, tokenizer, ctx)
    vaf_weight = 1 / (1 + np.exp(-vaf_prior_strength * (candidate.vaf - 0.005)))
    # Scalar combination: higher VAF pushes the score toward 1 if the model
    # already predicts reversion; at low VAF the model's score dominates.
    reversion_score = float(
        vaf_weight * pred.reverts_probability + (1 - vaf_weight) * pred.reverts_probability * 0.7
    )
    return CtdnaReversionCall(
        candidate=candidate,
        restores_probability=pred.reverts_probability,
        reversion_score=reversion_score,
        confidence=pred.confidence,
    )


def score_from_checkpoint(
    checkpoint: Path,
    candidates: list[CtdnaCandidate],
    wildtype_by_gene: dict[str, str],
) -> list[CtdnaReversionCall]:
    """Convenience wrapper that loads the model once and scores every candidate."""
    model, tokenizer = load(checkpoint)
    out: list[CtdnaReversionCall] = []
    for c in candidates:
        wt = wildtype_by_gene[c.gene]
        out.append(score_candidate(model, tokenizer, wt, c))
    return out
