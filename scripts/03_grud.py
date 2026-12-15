"""Step 3 - temporal deep model: GRU-D on the raw irregular series (CPU here; same code runs on a Kaggle GPU).

Writes data/processed/preds_grud.parquet with columns grud@A and grud@B keyed by (patient_id, t).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from sepsis_ews import data, labels  # noqa: E402
from sepsis_ews.config import LABEL, MODELS, PID, PROCESSED, ROOT, T, TEST_FOLD, VAL_FOLD  # noqa: E402
from sepsis_ews.gru_d import SeqData, n_params, predict_grud, train_grud  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--sites", default="A,B")
args = ap.parse_args()

hourly = labels.add_folds(labels.add_onset(data.load())).sort([PID, T])
OUT = PROCESSED / "preds_grud.parquet"
out = pl.read_parquet(OUT) if OUT.exists() else hourly.filter(pl.col("fold").is_in([VAL_FOLD, TEST_FOLD])).select(PID, T)
log_lines = []


def log(msg):
    print(msg, flush=True); log_lines.append(msg)


for s in args.sites.split(","):
    t0 = time.time()
    tr = hourly.filter((pl.col("site") == s) & pl.col("fold").is_in([0, 1, 2]))
    va = hourly.filter((pl.col("site") == s) & (pl.col("fold") == VAL_FOLD))
    dtr = SeqData(tr)
    dva = SeqData(va, dtr.mean, dtr.std)
    model = train_grud(dtr, tr[LABEL].to_numpy().astype(np.float32), tr["train_mask"].to_numpy().astype(np.float32),
                       dva, va[LABEL].to_numpy(), epochs=args.epochs, log=lambda m: log(f"[{s}] {m}"))
    ev = hourly.filter(pl.col("fold").is_in([VAL_FOLD, TEST_FOLD]))
    dev = SeqData(ev, dtr.mean, dtr.std)
    p = predict_grud(model, dev)
    out = out.drop(f"grud@{s}", strict=False).join(ev.select(PID, T).with_columns(pl.Series(f"grud@{s}", p)), on=[PID, T], how="left")
    torch.save({"state_dict": model.state_dict(), "mean": dtr.mean, "std": dtr.std}, MODELS / f"grud_at_{s}.pt")
    log(f"[{s}] params {n_params(model)}, total {time.time() - t0:.0f}s")
    out.write_parquet(OUT)

with open(ROOT / "reports" / "grud_training.log", "a") as fh:
    fh.write("\n".join(log_lines) + "\n")
with open(ROOT / "reports" / "runs.jsonl", "a") as fh:
    fh.write(json.dumps({"run": "grud", "log": log_lines}) + "\n")
