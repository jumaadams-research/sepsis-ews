"""GRU-D (Che et al., Sci Rep 2018): a GRU that handles irregular sampling with
learned decay of the last observation towards the empirical mean (input decay)
and of the hidden state (hidden decay), driven by time since last observation.

Input per hour: raw value x (z-scored, 0 where missing), mask m, delta d
(hours since last observation, scaled). Static covariates are concatenated to
every step. The model is causal by construction (unidirectional recurrence),
so the output at hour t only sees hours <= t.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .config import DYNAMIC, PID, T


class GRUDCell(nn.Module):
    def __init__(self, n_in: int, n_static: int, n_hidden: int):
        super().__init__()
        self.n_in = n_in
        self.gamma_x = nn.Parameter(torch.zeros(n_in))  # diagonal input decay
        self.b_gx = nn.Parameter(torch.zeros(n_in))
        self.gamma_h = nn.Linear(n_in, n_hidden)
        self.gru = nn.GRUCell(n_in * 2 + n_static, n_hidden)

    def forward(self, x, m, d, x_last, x_mean, s, h):
        gx = torch.exp(-torch.relu(self.gamma_x * d + self.b_gx))
        gh = torch.exp(-torch.relu(self.gamma_h(d)))
        x_hat = m * x + (1 - m) * (gx * x_last + (1 - gx) * x_mean)
        h = gh * h
        return self.gru(torch.cat([x_hat, m, s], dim=1), h)


class GRUD(nn.Module):
    def __init__(self, n_in: int, n_static: int, n_hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.cell = GRUDCell(n_in, n_static, n_hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        self.n_hidden = n_hidden

    def forward(self, X, M, D, S, x_mean):
        B, L, _ = X.shape
        h = X.new_zeros(B, self.n_hidden)
        x_last = x_mean.expand(B, -1).clone()
        outs = []
        for t in range(L):
            x, m, d = X[:, t], M[:, t], D[:, t]
            h = self.cell(x, m, d, x_last, x_mean, S, h)
            x_last = torch.where(m > 0, x, x_last)
            outs.append(h)
        H = torch.stack(outs, 1)
        return self.head(H).squeeze(-1)


class SeqData:
    """Builds per-patient tensors from the raw hourly table (one patient = one sequence)."""

    STATIC = ["Age", "Gender", "unit1", "unit2", "unit_unknown", "HospAdmTime"]

    def __init__(self, hourly, mean=None, std=None, max_len: int = 336):
        import polars as pl
        df = hourly.sort([PID, T])
        df = df.with_columns(
            (pl.col("Unit1") == 1).fill_null(False).cast(pl.Float32).alias("unit1"),
            (pl.col("Unit2") == 1).fill_null(False).cast(pl.Float32).alias("unit2"),
            (pl.col("Unit1").is_null() & pl.col("Unit2").is_null()).cast(pl.Float32).alias("unit_unknown"),
        )
        X = df.select(DYNAMIC).to_numpy().astype(np.float32)
        if mean is None:
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean = np.nan_to_num(np.nanmean(X, 0)); std = np.nan_to_num(np.nanstd(X, 0), nan=1.0) + 1e-6
        self.mean, self.std = mean.astype(np.float32), std.astype(np.float32)
        M = (~np.isnan(X)).astype(np.float32)
        Xz = np.nan_to_num((X - self.mean) / self.std, nan=0.0)
        Xz = np.clip(Xz, -6, 6)
        # always-observed time channel: log ICU hour (risk depends strongly on time in ICU)
        tch = (np.log1p(df[T].to_numpy().astype(np.float32)) / 3.0)[:, None]
        Xz = np.hstack([Xz, tch]); M = np.hstack([M, np.ones_like(tch)])
        St = df.select(self.STATIC).to_numpy().astype(np.float32)
        St[:, 0] = (St[:, 0] - 62) / 16
        St[:, 5] = np.clip(np.nan_to_num(St[:, 5]) / -100, -5, 5)
        St = np.nan_to_num(St)
        pids = df[PID].to_numpy()
        starts = np.r_[0, np.flatnonzero(pids[1:] != pids[:-1]) + 1, len(pids)]
        self.seqs = []
        for a, b in zip(starts[:-1], starts[1:]):
            b2 = min(b, a + max_len)
            m = M[a:b2]
            d = np.zeros_like(m)
            for t in range(1, len(m)):  # hours since last observation, per variable
                d[t] = np.where(m[t - 1] > 0, 1.0, d[t - 1] + 1.0)
            self.seqs.append((Xz[a:b2], m, np.log1p(d), St[a]))
        self.row_slices = [(a, min(b, a + max_len), b) for a, b in zip(starts[:-1], starts[1:])]

    def batch(self, idx):
        L = max(len(self.seqs[i][0]) for i in idx)
        n_in = self.seqs[idx[0]][0].shape[1]
        X = np.zeros((len(idx), L, n_in), np.float32); M = np.zeros_like(X); D = np.zeros_like(X)
        S = np.stack([self.seqs[i][3] for i in idx])
        for k, i in enumerate(idx):
            x, m, d, _ = self.seqs[i]; n = len(x)
            X[k, :n], M[k, :n], D[k, :n] = x, m, d
        return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(D), torch.from_numpy(S)


def train_grud(train: SeqData, y_rows, w_rows, val: SeqData | None = None, yv_rows=None,
               epochs: int = 20, batch: int = 128, lr: float = 1.5e-3, seed: int = 0, log=print):
    """y_rows / w_rows: per-row label and loss weight aligned with train.row_slices order."""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(2)
    model = GRUD(train.seqs[0][0].shape[1], train.seqs[0][3].shape[0])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_batches = int(np.ceil(len(train.seqs) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=0.15)
    x_mean = torch.zeros(1, train.seqs[0][0].shape[1])  # z-scored mean is 0
    Ys, Ws = [], []
    for (a, b2, _b) in train.row_slices:
        Ys.append(y_rows[a:b2]); Ws.append(w_rows[a:b2])
    pos = sum(float((y * w).sum()) for y, w in zip(Ys, Ws)); tot = sum(float(w.sum()) for w in Ws)
    pos_weight = torch.tensor(min((tot - pos) / max(pos, 1), 10.0))
    lengths = np.array([len(s[0]) for s in train.seqs])
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        order = np.argsort(lengths + np.random.rand(len(lengths)) * 8)  # length bucketing
        chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
        np.random.shuffle(chunks)
        tot_loss = 0.0
        for ch in chunks:
            X, M, D, S = train.batch(ch)
            Y = np.zeros(X.shape[:2], np.float32); W = np.zeros_like(Y)
            for k, i in enumerate(ch):
                n = len(Ys[i]); Y[k, :n] = Ys[i]; W[k, :n] = Ws[i]
            logits = model(X, M, D, S, x_mean)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.from_numpy(Y), weight=torch.from_numpy(W), pos_weight=pos_weight, reduction="sum"
            ) / max(W.sum(), 1)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot_loss += float(loss.detach())
        msg = f"epoch {ep + 1}: train loss {tot_loss / len(chunks):.4f}"
        if val is not None:
            from sklearn.metrics import average_precision_score
            pv = predict_grud(model, val)
            ap = average_precision_score(yv_rows, pv)
            msg += f" | val AUPRC {ap:.4f}"
            if ap > best:
                best = ap; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        log(msg)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_grud(model, data: SeqData, batch: int = 256) -> np.ndarray:
    """Per-row probabilities aligned with the hourly table order (rows beyond max_len get the last value)."""
    model.eval()
    x_mean = torch.zeros(1, data.seqs[0][0].shape[1])
    n_rows = data.row_slices[-1][2]
    out = np.zeros(n_rows, np.float32)
    lengths = np.array([len(s[0]) for s in data.seqs]); order = np.argsort(lengths)
    for i in range(0, len(order), batch):
        ch = order[i:i + batch]
        X, M, D, S = data.batch(ch)
        p = torch.sigmoid(model(X, M, D, S, x_mean)).numpy()
        for k, j in enumerate(ch):
            a, b2, b = data.row_slices[j]
            out[a:b2] = p[k, : b2 - a]
            if b > b2:
                out[b2:b] = p[k, b2 - a - 1]
    return out


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


_ = math  # keep import for type hints in notebooks
