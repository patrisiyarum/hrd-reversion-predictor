"""ESM-2 backbone + indel-aware classification head.

Architecture:

    ESM-2 encoder (frozen or LoRA-adapted)
        └── window-pooled hidden states (wildtype + mutant)
            └── concat → Linear(2H, 256) → GELU → Dropout(0.1)
                        → Linear(256, 1) → sigmoid
                        → P(variant is functional | reverts the LOF state)

We train two heads in parallel:
  - functional: predicts whether the indel is functional at all (MaveDB score
    above LOF threshold). This is the core supervised signal.
  - reverts: conditional head that, given a variant already known to be LOF,
    predicts whether a candidate indel on the SAME locus shifts the state
    back to functional. Trained on pairs within each scoreset.

The first head is enough to reproduce Findlay / Huang's functional-classification
baseline. The second head is the novel contribution for ctDNA reversion calling.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "facebook/esm2_t33_650M_UR50D"
    hidden: int = 256
    dropout: float = 0.1
    freeze_backbone: bool = True
    lora_rank: int = 0   # 0 = no LoRA; >0 = attach LoRA adapters at this rank


class ReversionModel(nn.Module):
    """ESM-2 + two-head classifier (functional + reverts)."""

    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.backbone = AutoModel.from_pretrained(cfg.backbone)
        bb_hidden = AutoConfig.from_pretrained(cfg.backbone).hidden_size

        if cfg.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if cfg.lora_rank > 0:
            self._attach_lora(cfg.lora_rank)

        # Classifier sees concat(wt_pool, mt_pool) -> 2 * bb_hidden.
        in_dim = 2 * bb_hidden
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.head_functional = nn.Linear(cfg.hidden, 1)
        self.head_reverts = nn.Linear(cfg.hidden, 1)

    def _attach_lora(self, rank: int) -> None:
        """Light LoRA scaffold. Real finetuning should use peft.get_peft_model
        around the backbone before this class is instantiated; this method
        is here so the constructor path documents the knob.
        """
        # Implementation deferred to peft integration in train.py.

    def _pool(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state  # (B, T, H)
        m = mask.unsqueeze(-1).float()
        return (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)

    def forward(
        self,
        wt_ids: torch.Tensor,
        wt_mask: torch.Tensor,
        mt_ids: torch.Tensor,
        mt_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        wt_pool = self._pool(wt_ids, wt_mask)
        mt_pool = self._pool(mt_ids, mt_mask)
        feat = self.trunk(torch.cat([wt_pool, mt_pool], dim=-1))
        return {
            "functional_logit": self.head_functional(feat).squeeze(-1),
            "reverts_logit": self.head_reverts(feat).squeeze(-1),
        }
