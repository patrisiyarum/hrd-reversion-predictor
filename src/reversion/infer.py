"""Inference API for ReversionModel: single-variant scoring + batched eval."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from reversion.features import IndelContext, window_protein_context
from reversion.model import ModelConfig, ReversionModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReversionPrediction:
    functional_probability: float
    reverts_probability: float
    confidence: str  # "low" | "moderate" | "high"


def load(path: Path, device: str | None = None) -> tuple[ReversionModel, object]:
    """Load a saved checkpoint + its tokenizer."""
    from transformers import AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path / "reversion.pt", map_location=device)
    cfg = ModelConfig(**ckpt["config"])
    model = ReversionModel(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone)
    return model, tokenizer


def predict_one(
    model: ReversionModel,
    tokenizer,
    ctx: IndelContext,
    max_len: int = 128,
) -> ReversionPrediction:
    wt_seq, mt_seq = window_protein_context(ctx)
    wt_enc = tokenizer(wt_seq, padding="max_length", truncation=True,
                       max_length=max_len, return_tensors="pt")
    mt_enc = tokenizer(mt_seq, padding="max_length", truncation=True,
                       max_length=max_len, return_tensors="pt")
    device = next(model.parameters()).device
    with torch.no_grad():
        out = model(
            wt_ids=wt_enc["input_ids"].to(device),
            wt_mask=wt_enc["attention_mask"].to(device),
            mt_ids=mt_enc["input_ids"].to(device),
            mt_mask=mt_enc["attention_mask"].to(device),
        )
    p_func = torch.sigmoid(out["functional_logit"]).item()
    p_rev = torch.sigmoid(out["reverts_logit"]).item()
    if 0.35 <= p_func <= 0.65:
        conf = "low"
    elif 0.2 <= p_func <= 0.8:
        conf = "moderate"
    else:
        conf = "high"
    return ReversionPrediction(p_func, p_rev, conf)


def evaluate(
    model_dir: Path,
    test_path: Path,
    out_csv: Path | None = None,
) -> dict[str, float]:
    """Score every row of a test dataframe and report AUROC + AUPRC."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    model, tokenizer = load(model_dir)
    df = pd.read_parquet(test_path) if test_path.suffix == ".parquet" else pd.read_csv(test_path)
    preds: list[float] = []
    for _, r in df.iterrows():
        ctx = IndelContext(
            gene=r["gene"],
            wildtype=r["wildtype"],
            position=int(r["position"]),
            indel_kind=r["indel_kind"],
            inserted=r.get("inserted", ""),
            deleted_n=int(r.get("deleted_n", 0)),
        )
        p = predict_one(model, tokenizer, ctx)
        preds.append(p.functional_probability)
    y = df["label_lof"].values  # 1 = LOF, 0 = functional
    # Positive class in our head is "functional" — invert labels for metric.
    y_func = 1 - y
    auroc = roc_auc_score(y_func, preds)
    auprc = average_precision_score(y_func, preds)
    metrics = {"auroc": float(auroc), "auprc": float(auprc), "n": int(len(y))}
    if out_csv is not None:
        df_out = df.copy()
        df_out["pred_functional"] = preds
        df_out.to_csv(out_csv, index=False)
    logger.info("auroc=%.3f auprc=%.3f n=%d", auroc, auprc, len(y))
    return metrics


def main() -> None:
    import typer

    app = typer.Typer(add_completion=False)

    @app.command()
    def eval(  # noqa: A001 — typer loves short names
        model: Path,
        test: Path,
        out: Path | None = None,
    ) -> None:
        logging.basicConfig(level=logging.INFO)
        metrics = evaluate(model, test, out)
        print(metrics)

    app()


if __name__ == "__main__":
    main()
