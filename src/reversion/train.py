"""Training loop for ReversionModel.

CLI:
    python -m reversion.train \
        --data data/mavedb_indels.parquet \
        --backbone facebook/esm2_t33_650M_UR50D \
        --output models/reversion_v0/ \
        --epochs 10 --batch-size 32
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from reversion.data import stratified_split
from reversion.model import ModelConfig, ReversionModel

logger = logging.getLogger(__name__)


class IndelDataset(Dataset):
    """Packs (wt_window, mt_window, label) per row.

    Tokenisation happens in __init__ (one-time) so the hot path is tensor
    indexing. Memory footprint: ~ 100 bytes per row; a 10k-row dataset fits
    easily.
    """

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 128):
        from reversion.features import window_protein_context  # deferred import

        self.rows = df.reset_index(drop=True)
        self.labels = torch.tensor(self.rows["label_lof"].values, dtype=torch.float32)
        self.wt_ids: list[torch.Tensor] = []
        self.wt_mask: list[torch.Tensor] = []
        self.mt_ids: list[torch.Tensor] = []
        self.mt_mask: list[torch.Tensor] = []

        for _, r in self.rows.iterrows():
            # In the real pipeline, `wildtype` is read once per gene and joined
            # in via scripts/download_mavedb.py. Here we expect it in the row.
            from reversion.features import IndelContext

            ctx = IndelContext(
                gene=r["gene"],
                wildtype=r["wildtype"],
                position=int(r["position"]),
                indel_kind=r["indel_kind"],
                inserted=r.get("inserted", ""),
                deleted_n=int(r.get("deleted_n", 0)),
            )
            wt_seq, mt_seq = window_protein_context(ctx)
            wt_enc = tokenizer(wt_seq, padding="max_length", truncation=True,
                               max_length=max_len, return_tensors="pt")
            mt_enc = tokenizer(mt_seq, padding="max_length", truncation=True,
                               max_length=max_len, return_tensors="pt")
            self.wt_ids.append(wt_enc["input_ids"].squeeze(0))
            self.wt_mask.append(wt_enc["attention_mask"].squeeze(0))
            self.mt_ids.append(mt_enc["input_ids"].squeeze(0))
            self.mt_mask.append(mt_enc["attention_mask"].squeeze(0))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        return {
            "wt_ids": self.wt_ids[i],
            "wt_mask": self.wt_mask[i],
            "mt_ids": self.mt_ids[i],
            "mt_mask": self.mt_mask[i],
            "label": self.labels[i],
        }


def train(
    data_path: Path,
    backbone: str,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 0,
) -> None:
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("training on %s", device)

    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)
    split = stratified_split(df, seed=seed)
    logger.info("split: %s", split.summary())

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    cfg = ModelConfig(backbone=backbone)
    model = ReversionModel(cfg).to(device)

    train_ds = IndelDataset(split.train, tokenizer)
    val_ds = IndelDataset(split.val, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in train_dl:
            opt.zero_grad()
            out = model(
                wt_ids=batch["wt_ids"].to(device),
                wt_mask=batch["wt_mask"].to(device),
                mt_ids=batch["mt_ids"].to(device),
                mt_mask=batch["mt_mask"].to(device),
            )
            loss = loss_fn(out["functional_logit"], batch["label"].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(batch["label"])

        # Validation pass: same loss on held-out val split. The classifier
        # head is small, so overfit shows up within a handful of epochs —
        # the val curve tells us when to stop.
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in val_dl:
                out = model(
                    wt_ids=batch["wt_ids"].to(device),
                    wt_mask=batch["wt_mask"].to(device),
                    mt_ids=batch["mt_ids"].to(device),
                    mt_mask=batch["mt_mask"].to(device),
                )
                val_loss = loss_fn(out["functional_logit"], batch["label"].to(device))
                val_total += val_loss.item() * len(batch["label"])
        logger.info(
            "epoch %d train_loss=%.4f val_loss=%.4f",
            epoch,
            total / len(train_ds),
            val_total / len(val_ds),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": asdict(cfg)},
        output_dir / "reversion.pt",
    )
    logger.info("saved model to %s", output_dir / "reversion.pt")


def main() -> None:
    import typer

    app = typer.Typer(add_completion=False)

    @app.command()
    def run(
        data: Path,
        backbone: str = "facebook/esm2_t33_650M_UR50D",
        output: Path = Path("models/reversion_v0"),
        epochs: int = 10,
        batch_size: int = 32,
        lr: float = 1e-4,
    ) -> None:
        logging.basicConfig(level=logging.INFO)
        train(data, backbone, output, epochs=epochs, batch_size=batch_size, lr=lr)

    app()


if __name__ == "__main__":
    main()
