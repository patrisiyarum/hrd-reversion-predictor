"""ESM-2 featurisation for BRCA1/2 indel reversion prediction.

Strategy: a candidate indel is described by its flanking protein context
(+/- WINDOW_RESIDUES amino acids of the reference protein around the indel
start), with the mutation encoded as a short insertion/deletion token in
the tokenised sequence. We pull contextual residue embeddings from
ESM-2 at the indel boundary — those last-layer hidden states are the
feature vector the downstream classifier operates on.

Why not just feed the whole protein? BRCA1 is 1,863 residues and BRCA2 is
3,418. Full-length forward passes at token level are expensive and waste
capacity on residues far from the indel. A 50-residue window on each side
matches the receptive field that matters for reading-frame chemistry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover — imports are heavy and lazily loaded
    import torch
    from transformers import AutoModel, AutoTokenizer

WINDOW_RESIDUES = 50
DEFAULT_ESM_MODEL = "facebook/esm2_t33_650M_UR50D"


@dataclass(frozen=True)
class IndelContext:
    """A candidate indel with the protein context a model will see.

    gene:       'BRCA1' | 'BRCA2' | 'PALB2' | 'RAD51C' | 'RAD51D'
    wildtype:   the reference protein sequence (full length)
    position:   1-indexed residue position where the indel begins
    indel_kind: 'ins' (insertion) | 'del' (deletion) | 'delins' (deletion+insertion)
    inserted:   for insertions, the inserted AA run; empty for deletions
    deleted_n:  for deletions, the count of deleted residues; 0 for insertions
    """

    gene: str
    wildtype: str
    position: int
    indel_kind: str
    inserted: str = ""
    deleted_n: int = 0


def window_protein_context(ctx: IndelContext, window: int = WINDOW_RESIDUES) -> tuple[str, str]:
    """Return (wildtype_window, mutant_window) amino-acid strings for the indel.

    Windows are `window` residues on each side of the indel start, clipped
    to the protein bounds. Mutant sequence applies the indel operation.
    Keeps the model's input fixed-ish in length regardless of protein size.
    """
    n = len(ctx.wildtype)
    if ctx.position < 1 or ctx.position > n:
        raise ValueError(
            f"position {ctx.position} out of bounds for {ctx.gene} (length {n})"
        )
    start = max(1, ctx.position - window)
    end = min(n, ctx.position + window)
    wt_window = ctx.wildtype[start - 1 : end]

    # Apply the indel to the wildtype to produce the mutant window.
    pre = ctx.wildtype[start - 1 : ctx.position - 1]
    if ctx.indel_kind == "ins":
        post = ctx.inserted + ctx.wildtype[ctx.position - 1 : end]
    elif ctx.indel_kind == "del":
        cut = ctx.position - 1 + ctx.deleted_n
        post = ctx.wildtype[cut:end]
    elif ctx.indel_kind == "delins":
        cut = ctx.position - 1 + ctx.deleted_n
        post = ctx.inserted + ctx.wildtype[cut:end]
    else:
        raise ValueError(f"unknown indel_kind {ctx.indel_kind!r}")
    mt_window = pre + post
    return wt_window, mt_window


def embed_with_esm2(
    sequences: list[str],
    model_name: str = DEFAULT_ESM_MODEL,
    device: str | None = None,
    batch_size: int = 8,
) -> np.ndarray:
    """Run ESM-2 and return a (N, hidden_dim) mean-pooled embedding per sequence.

    Mean-pooled over non-pad positions. For the downstream head we concatenate
    wildtype + mutant windows so the classifier sees both states.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state  # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0))


def features_for_indel(ctx: IndelContext, model_name: str = DEFAULT_ESM_MODEL) -> np.ndarray:
    """Wildtype + mutant window embeddings concatenated into one feature vector."""
    wt, mt = window_protein_context(ctx)
    emb = embed_with_esm2([wt, mt], model_name=model_name)
    return np.concatenate([emb[0], emb[1]], axis=0)
