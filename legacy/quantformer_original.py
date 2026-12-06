#!/usr/bin/env python3
"""
ORIGINAL user script, kept only to reproduce the original backtest. Model, features,
labels, walk-forward and execution_backtest logic are unchanged; `__future__` dunder
fixed, file/checkpoint export plumbing trimmed, run_fold returns objects instead.
Do not use for trading - see ../xau_pipeline.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass
class Config:
    bar_minutes: int = 5
    horizon: int = 12
    seq_len: int = 256
    rv_measure_window: int = 48
    barrier_up: float = 1.0
    barrier_down: float = 1.0
    har_windows_mult: Tuple[int, ...] = (1, 4, 24)
    har_min_train_rows: int = 2_000
    har_refit_block: int = 512
    train_days: int = 180
    val_days: int = 30
    test_days: int = 30
    step_days: int = 30
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 768
    dropout: float = 0.10
    batch_size: int = 256
    epochs: int = 30
    patience: int = 6
    lr: float = 3e-4
    weight_decay: float = 1e-2
    w_cls: float = 1.0
    w_mfe: float = 0.5
    w_mae: float = 0.5
    w_rv: float = 0.25
    rv_scale: float = 1e6
    rq_scale: float = 1e12
    sigma_floor: float = 1e-8
    eps: float = 1e-12
    seed: int = 42
    num_workers: int = 0
    spread_usd: float = 0.30
    slippage_usd: float = 0.05
    commission_usd_per_oz_round_trip: float = 0.0
    entry_probability_threshold: float = 0.55
    excursion_ratio_threshold: float = 1.25


MODEL_FEATURES = [
    "ret_1", "hl_range", "co_body",
    "log_rv", "log_rs_pos", "log_rs_neg", "log_bpv", "log_jump", "log_rq",
    "jump_share", "down_share",
    "log_rv_hat",
    "tod_sin", "tod_cos", "dow_sin", "dow_cos",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")
    out = df.copy()
    for c in required:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if out[required].isna().any().any():
        raise ValueError("OHLC contains NaN/non-numeric values")
    if (out[required] <= 0).any().any():
        raise ValueError("OHLC prices must be > 0")
    if (out["high"] < out[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid OHLC: high below open/close/low")
    if (out["low"] > out[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC: low above open/close/high")
    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError("Duplicate timestamps detected")
    return out


def generate_synthetic_ohlc(cfg: Config, days: int = 25, start: str = "2024-01-02T00:00:00Z") -> pd.DataFrame:
    n = int(days * 24 * 60 / cfg.bar_minutes)
    idx = pd.date_range(start=start, periods=n, freq=f"{cfg.bar_minutes}min", tz="UTC")
    rng = np.random.default_rng(cfg.seed)
    eps = rng.normal(size=n)
    vol = np.empty(n, dtype=np.float64)
    vol[0] = 4.0e-4
    for i in range(1, n):
        vol[i] = 0.96 * vol[i - 1] + 0.04 * (2.5e-4 + 4.0e-4 * abs(eps[i - 1]))
    ret = vol * eps
    close = 2300.0 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(scale=0.65, size=n)) * vol * close
    high = np.maximum(open_, close) + wick
    low = np.maximum(np.minimum(open_, close) - wick, 1e-6)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def demo_config() -> Config:
    return Config(
        seq_len=32, har_min_train_rows=400, har_refit_block=256, train_days=10, val_days=3, test_days=3,
        step_days=3, d_model=32, nhead=4, num_layers=1, dim_feedforward=96, epochs=1, patience=1,
    )


# Set by run_legacy.py --allow-session-gap: treat gaps up to N minutes as contiguous so the
# original feature windows can be filled at all on broker data with a daily rollover break.
MAX_CONTIGUOUS_GAP_MIN = None


def _contig(delta_min: np.ndarray, bar_minutes: int) -> np.ndarray:
    if MAX_CONTIGUOUS_GAP_MIN is None:
        return np.isclose(delta_min, bar_minutes, atol=1e-9)
    return (delta_min >= bar_minutes - 1e-9) & (delta_min <= MAX_CONTIGUOUS_GAP_MIN)


def _regular_step_mask(index: pd.DatetimeIndex, bar_minutes: int) -> np.ndarray:
    delta_min = index.to_series().diff().dt.total_seconds().div(60.0)
    return _contig(delta_min.to_numpy(dtype=float), bar_minutes)


def add_realized_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.copy()
    log_c = np.log(out["close"].astype(float))
    delta_min = out.index.to_series().diff().dt.total_seconds().div(60.0)
    regular_step = pd.Series(
        _contig(delta_min.to_numpy(dtype=float), cfg.bar_minutes),
        index=out.index,
    )
    r = log_c.diff().where(regular_step)
    out["ret_1"] = r
    out["hl_range"] = np.log(out["high"] / out["low"])
    out["co_body"] = np.log(out["close"] / out["open"])
    W = cfg.rv_measure_window
    r2 = r.pow(2)
    r4 = r.pow(4)
    pos2 = r2.where(r > 0, 0.0).where(r.notna())
    neg2 = r2.where(r < 0, 0.0).where(r.notna())
    out["rv"] = r2.rolling(W, min_periods=W).sum()
    out["rs_pos"] = pos2.rolling(W, min_periods=W).sum()
    out["rs_neg"] = neg2.rolling(W, min_periods=W).sum()
    pair_abs = r.abs() * r.shift(1).abs()
    bpv_const = math.pi / 2.0 * W / (W - 1.0)
    out["bpv"] = bpv_const * pair_abs.rolling(W - 1, min_periods=W - 1).sum()
    out["jump"] = (out["rv"] - out["bpv"]).clip(lower=0.0)
    out["rq"] = W / 3.0 * r4.rolling(W, min_periods=W).sum()
    eps = cfg.eps
    denom = out["rv"].clip(lower=eps)
    out["jump_share"] = out["jump"] / denom
    out["down_share"] = out["rs_neg"] / denom
    s = cfg.rv_scale
    q = cfg.rq_scale
    out["log_rv"] = np.log1p(out["rv"].clip(lower=0) * s)
    out["log_rs_pos"] = np.log1p(out["rs_pos"].clip(lower=0) * s)
    out["log_rs_neg"] = np.log1p(out["rs_neg"].clip(lower=0) * s)
    out["log_bpv"] = np.log1p(out["bpv"].clip(lower=0) * s)
    out["log_jump"] = np.log1p(out["jump"].clip(lower=0) * s)
    out["log_rq"] = np.log1p(out["rq"].clip(lower=0) * q)
    return out


def add_future_rv_target(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.copy()
    r2 = out["ret_1"].pow(2).to_numpy(np.float64)
    H = cfg.horizon
    n = len(out)
    target = np.full(n, np.nan)
    for t in range(n - H):
        future = r2[t + 1:t + H + 1]
        if np.isfinite(future).all():
            target[t] = future.sum()
    out["future_rv"] = target
    out["future_rv_log"] = np.log1p(np.clip(target, 0, None) * cfg.rv_scale)
    return out


def add_har_features(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.copy()
    r2 = out["ret_1"].pow(2)
    for mult in cfg.har_windows_mult:
        w = cfg.horizon * mult
        rv = r2.rolling(w, min_periods=w).sum() / float(mult)
        out[f"log_har_rv_x{mult}"] = np.log1p(rv.clip(lower=0.0) * cfg.rv_scale)
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    minutes = out.index.hour * 60 + out.index.minute
    phase = 2.0 * np.pi * minutes / (24.0 * 60.0)
    out["tod_sin"] = np.sin(phase)
    out["tod_cos"] = np.cos(phase)
    dow_phase = 2.0 * np.pi * out.index.dayofweek / 7.0
    out["dow_sin"] = np.sin(dow_phase)
    out["dow_cos"] = np.cos(dow_phase)
    return out


class HARLikeRVForecaster:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.feature_names = [f"log_har_rv_x{x}" for x in cfg.har_windows_mult]
        self.model = LinearRegression()
        self.is_fit = False

    def _valid_xy(self, df, positions):
        x = df.iloc[positions][self.feature_names].to_numpy(np.float64)
        y = df.iloc[positions]["future_rv_log"].to_numpy(np.float64)
        valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
        return x[valid], y[valid], positions[valid]

    def fit(self, df, positions):
        positions = np.asarray(positions, dtype=int)
        x, y, _ = self._valid_xy(df, positions)
        if len(y) < max(20, min(100, self.cfg.har_min_train_rows // 10)):
            raise ValueError(f"Too few valid HAR rows: {len(y)}")
        self.model.fit(x, y)
        self.is_fit = True
        return self

    def predict_rv(self, df, positions):
        if not self.is_fit:
            raise RuntimeError("HAR forecaster is not fitted")
        positions = np.asarray(positions, dtype=int)
        x = df.iloc[positions][self.feature_names].to_numpy(np.float64)
        pred = np.full(len(positions), np.nan, dtype=np.float64)
        valid = np.isfinite(x).all(axis=1)
        if valid.any():
            ylog = self.model.predict(x[valid])
            rv = np.expm1(ylog) / self.cfg.rv_scale
            pred[valid] = np.clip(rv, self.cfg.sigma_floor ** 2, None)
        return pred

    def to_dict(self):
        return {
            "feature_names": self.feature_names,
            "coefficients": self.model.coef_.tolist(),
            "intercept": float(self.model.intercept_),
        }


def prequential_train_rv_predictions(df, train_positions, cfg):
    pred = np.full(len(df), np.nan)
    pmin = int(train_positions.min())
    pmax = int(train_positions.max())
    start = pmin + cfg.har_min_train_rows
    for s in range(start, pmax + 1, cfg.har_refit_block):
        e = min(s + cfg.har_refit_block - 1, pmax)
        block = train_positions[(train_positions >= s) & (train_positions <= e)]
        fit_pos = train_positions[train_positions + cfg.horizon < s]
        if len(fit_pos) < cfg.har_min_train_rows:
            continue
        rv_model = HARLikeRVForecaster(cfg)
        try:
            rv_model.fit(df, fit_pos)
        except ValueError:
            continue
        pred[block] = rv_model.predict_rv(df, block)
    return pred


def add_path_labels(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    H = cfg.horizon
    sigma = np.sqrt(np.clip(out["rv_hat"].to_numpy(np.float64), cfg.sigma_floor ** 2, None))
    log_o = np.log(out["open"].to_numpy(np.float64))
    log_c = np.log(out["close"].to_numpy(np.float64))
    log_h = np.log(out["high"].to_numpy(np.float64))
    log_l = np.log(out["low"].to_numpy(np.float64))
    step_ok = _regular_step_mask(out.index, cfg.bar_minutes)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    mfe_z = np.full(n, np.nan)
    mae_z = np.full(n, np.nan)
    terminal_ret = np.full(n, np.nan)
    fp = np.full(n, -1, dtype=np.int64)
    tie = np.zeros(n, dtype=bool)
    for t in range(0, n - H):
        if not np.isfinite(sigma[t]) or sigma[t] <= 0:
            continue
        if not step_ok[t + 1:t + H + 1].all():
            continue
        entry_log_mid = log_o[t + 1]
        future_high = log_h[t + 1:t + H + 1] - entry_log_mid
        future_low = log_l[t + 1:t + H + 1] - entry_log_mid
        mfe[t] = max(float(np.max(future_high)), 0.0)
        mae[t] = max(float(np.max(-future_low)), 0.0)
        mfe_z[t] = mfe[t] / sigma[t]
        mae_z[t] = mae[t] / sigma[t]
        terminal_ret[t] = log_c[t + H] - entry_log_mid
        up_hit = future_high >= cfg.barrier_up * sigma[t]
        down_hit = future_low <= -cfg.barrier_down * sigma[t]
        upper_first = int(np.argmax(up_hit)) + 1 if up_hit.any() else H + 1
        lower_first = int(np.argmax(down_hit)) + 1 if down_hit.any() else H + 1
        if upper_first == lower_first and upper_first <= H:
            tie[t] = True
            fp[t] = -1
        elif upper_first < lower_first:
            fp[t] = 2
        elif lower_first < upper_first:
            fp[t] = 0
        else:
            fp[t] = 1
    out["forecast_sigma"] = sigma
    out["mfe"] = mfe
    out["mae"] = mae
    out["mfe_z"] = mfe_z
    out["mae_z"] = mae_z
    out["terminal_ret"] = terminal_ret
    out["fp_class"] = fp
    out["tie"] = tie
    out["label_valid"] = (
        (out["fp_class"] >= 0)
        & np.isfinite(out["mfe_z"])
        & np.isfinite(out["mae_z"])
        & np.isfinite(out["future_rv_log"])
    )
    return out


@dataclass
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def build_folds(index: pd.DatetimeIndex, cfg: Config) -> List[Fold]:
    if len(index) == 0:
        return []
    start = index.min().floor("D")
    last = index.max()
    folds: List[Fold] = []
    fid = 0
    while True:
        train_start = start + pd.Timedelta(days=fid * cfg.step_days)
        train_end = train_start + pd.Timedelta(days=cfg.train_days) - pd.Timedelta(microseconds=1)
        val_start = train_end + pd.Timedelta(microseconds=1)
        val_end = val_start + pd.Timedelta(days=cfg.val_days) - pd.Timedelta(microseconds=1)
        test_start = val_end + pd.Timedelta(microseconds=1)
        test_end = test_start + pd.Timedelta(days=cfg.test_days) - pd.Timedelta(microseconds=1)
        if test_end > last:
            break
        folds.append(Fold(fid, train_start, train_end, val_start, val_end, test_start, test_end))
        fid += 1
    return folds


def positions_between(index, start, end):
    mask = (index >= start) & (index <= end)
    return np.flatnonzero(mask)


def purge_positions(positions, segment_end_pos, horizon):
    positions = np.asarray(positions, dtype=int)
    return positions[positions + horizon <= segment_end_pos]


class RegressionHead(nn.Module):
    def __init__(self, d_model: int, positive: bool = False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.positive = positive

    def forward(self, x):
        y = self.net(x).squeeze(-1)
        return F.softplus(y) if self.positive else y


class QuantformerMultiHead(nn.Module):
    def __init__(self, n_features, seq_len, d_model=256, nhead=8, num_layers=6, dim_feedforward=768, dropout=0.10):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + 1, d_model))
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 3)
        )
        self.mfe_head = RegressionHead(d_model, positive=True)
        self.mae_head = RegressionHead(d_model, positive=True)
        self.rv_head = RegressionHead(d_model, positive=True)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        z = self.input_proj(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        z = torch.cat([cls, z], dim=1)
        z = z + self.pos_embed[:, :z.shape[1]]
        z = self.input_dropout(z)
        z = self.encoder(z)
        h = self.norm(z[:, 0])
        return {"logits": self.cls_head(h), "mfe": self.mfe_head(h), "mae": self.mae_head(h), "rv": self.rv_head(h)}


def multitask_loss(out, batch, cfg):
    l_cls = F.cross_entropy(out["logits"], batch["y_cls"])
    l_mfe = F.huber_loss(out["mfe"], batch["y_mfe"], delta=1.0)
    l_mae = F.huber_loss(out["mae"], batch["y_mae"], delta=1.0)
    l_rv = F.huber_loss(out["rv"], batch["y_rv"], delta=1.0)
    return cfg.w_cls * l_cls + cfg.w_mfe * l_mfe + cfg.w_mae * l_mae + cfg.w_rv * l_rv


class SequenceDataset(Dataset):
    def __init__(self, features, frame, end_positions, seq_len):
        self.features = features.astype(np.float32, copy=False)
        self.frame = frame
        self.seq_len = seq_len
        valid: List[int] = []
        lv = frame["label_valid"].to_numpy()
        for p in np.asarray(end_positions, dtype=int):
            if p - seq_len + 1 < 0:
                continue
            x = self.features[p - seq_len + 1:p + 1]
            if not np.isfinite(x).all():
                continue
            if not bool(lv[p]):
                continue
            valid.append(int(p))
        self.positions = np.asarray(valid, dtype=int)
        self._cls = frame["fp_class"].to_numpy()
        self._mfe = frame["mfe_z"].to_numpy()
        self._mae = frame["mae_z"].to_numpy()
        self._rv = frame["future_rv_log"].to_numpy()

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        p = int(self.positions[idx])
        x = self.features[p - self.seq_len + 1:p + 1]
        return {
            "x": torch.from_numpy(x),
            "y_cls": torch.tensor(int(self._cls[p]), dtype=torch.long),
            "y_mfe": torch.tensor(float(self._mfe[p]), dtype=torch.float32),
            "y_mae": torch.tensor(float(self._mae[p]), dtype=torch.float32),
            "y_rv": torch.tensor(float(self._rv[p]), dtype=torch.float32),
            "pos": torch.tensor(p, dtype=torch.long),
        }


class InferenceSequenceDataset(Dataset):
    def __init__(self, features, end_positions, seq_len):
        self.features = features.astype(np.float32, copy=False)
        self.seq_len = int(seq_len)
        self.positions = np.asarray([
            int(p) for p in end_positions
            if p - self.seq_len + 1 >= 0
            and np.isfinite(self.features[p - self.seq_len + 1:p + 1]).all()
        ], dtype=np.int64)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        p = int(self.positions[idx])
        return {"x": torch.from_numpy(self.features[p - self.seq_len + 1:p + 1]), "pos": torch.tensor(p, dtype=torch.long)}


def infer_all_signals(model, loader, device):
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x)
            probs = torch.softmax(out["logits"], dim=-1).float().cpu().numpy()
            mfe = out["mfe"].float().cpu().numpy()
            mae = out["mae"].float().cpu().numpy()
            for i, pp in enumerate(batch["pos"]):
                rows.append({
                    "pos": int(pp), "p_lower": float(probs[i, 0]), "p_timeout": float(probs[i, 1]),
                    "p_upper": float(probs[i, 2]), "pred_mfe": float(mfe[i]), "pred_mae": float(mae[i]),
                })
    return pd.DataFrame(rows)


def _to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def evaluate_loader(model, loader, device, cfg):
    model.eval()
    rows = []
    losses = []
    with torch.no_grad():
        for batch in loader:
            b = _to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(b["x"])
                loss = multitask_loss(out, b, cfg)
            losses.append(float(loss.detach().cpu()))
            prob = torch.softmax(out["logits"], dim=-1).float().cpu().numpy()
            pred_cls = prob.argmax(axis=1)
            for i in range(len(pred_cls)):
                rows.append({"pos": int(batch["pos"][i]), "y_cls": int(batch["y_cls"][i]), "pred_cls": int(pred_cls[i])})
    pred_df = pd.DataFrame(rows)
    if pred_df.empty:
        return {"loss": float("nan")}, pred_df
    y = pred_df["y_cls"].to_numpy()
    yp = pred_df["pred_cls"].to_numpy()
    metrics = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(y, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yp)),
        "macro_f1": float(f1_score(y, yp, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, yp, labels=[0, 1, 2]).tolist(),
    }
    return metrics, pred_df


def choose_direction(r, cfg):
    mfe = max(float(r.pred_mfe), cfg.eps)
    mae = max(float(r.pred_mae), cfg.eps)
    long_ok = float(r.p_upper) >= cfg.entry_probability_threshold and mfe / mae >= cfg.excursion_ratio_threshold
    short_ok = float(r.p_lower) >= cfg.entry_probability_threshold and mae / mfe >= cfg.excursion_ratio_threshold
    if long_ok == short_ok:
        return 0
    return 1 if long_ok else -1


def execution_backtest(pred_df, df, cfg, test_start_pos, test_end_pos):
    half = cfg.spread_usd / 2.0
    slip = cfg.slippage_usd
    executed = []
    last_exit_pos = test_start_pos - 1
    skip = {"flat": 0, "overlap": 0, "missing_bars": 0, "window_end": 0, "invalid_sigma": 0}
    prices = df[["open", "high", "low", "close", "forecast_sigma"]]
    dt = pd.Timedelta(minutes=cfg.bar_minutes)
    for r in pred_df.sort_values("pos").itertuples(index=False):
        p = int(r.pos)
        if p < test_start_pos or p > test_end_pos:
            continue
        side = choose_direction(r, cfg)
        if side == 0:
            skip["flat"] += 1
            continue
        if p < last_exit_pos:
            skip["overlap"] += 1
            continue
        entry_idx = p + 1
        timeout_idx = entry_idx + cfg.horizon - 1
        if timeout_idx > test_end_pos or entry_idx >= len(prices):
            skip["window_end"] += 1
            continue
        if not _contig(np.array([(prices.index[entry_idx] - prices.index[p]) / pd.Timedelta(minutes=1)]), cfg.bar_minutes)[0]:
            skip["missing_bars"] += 1
            continue
        sigma = float(prices.iloc[p].forecast_sigma)
        if not np.isfinite(sigma) or sigma <= 0:
            skip["invalid_sigma"] += 1
            continue
        entry_mid = float(prices.iloc[entry_idx].open)
        entry_price = entry_mid + half + slip if side == 1 else entry_mid - half - slip
        if side == 1:
            tp = entry_price * math.exp(cfg.barrier_up * sigma)
            sl = entry_price * math.exp(-cfg.barrier_down * sigma)
        else:
            tp = entry_price * math.exp(-cfg.barrier_down * sigma)
            sl = entry_price * math.exp(cfg.barrier_up * sigma)
        reason = "TIMEOUT"
        exit_price = float("nan")
        exit_idx = timeout_idx
        for j in range(entry_idx, timeout_idx + 1):
            bar = prices.iloc[j]
            shift = -half if side == 1 else half
            oq = float(bar.open) + shift
            hq = float(bar.high) + shift
            lq = float(bar.low) + shift
            cq = float(bar.close) + shift
            if side == 1:
                gap_stop = oq <= sl
                gap_tp = oq >= tp
                stop_hit = lq <= sl
                tp_hit = hq >= tp
            else:
                gap_stop = oq >= sl
                gap_tp = oq <= tp
                stop_hit = hq >= sl
                tp_hit = lq <= tp
            if gap_stop:
                exit_price = oq - slip if side == 1 else oq + slip
                reason = "SL_GAP" if j > entry_idx else "SL_ENTRY_SPREAD"
            elif gap_tp:
                exit_price = tp - slip if side == 1 else tp + slip
                reason = "TP"
            elif stop_hit:
                exit_price = sl - slip if side == 1 else sl + slip
                reason = "SL_BOTH" if tp_hit else "SL"
            elif tp_hit:
                exit_price = tp - slip if side == 1 else tp + slip
                reason = "TP"
            elif j == timeout_idx:
                exit_price = cq - slip if side == 1 else cq + slip
                reason = "TIMEOUT"
            else:
                continue
            exit_idx = j
            break
        net_price_pnl = side * (exit_price - entry_price) - cfg.commission_usd_per_oz_round_trip
        executed.append({
            "signal_time": str(prices.index[p]), "direction": "LONG" if side == 1 else "SHORT",
            "p_upper": float(r.p_upper), "p_lower": float(r.p_lower),
            "pred_mfe": float(r.pred_mfe), "pred_mae": float(r.pred_mae),
            "forecast_sigma": sigma, "entry_price": entry_price, "take_profit": tp, "stop_loss": sl,
            "exit_price": exit_price, "exit_reason": reason, "bars_held": exit_idx - entry_idx + 1,
            "pnl_usd_per_oz": net_price_pnl,
        })
        last_exit_pos = exit_idx
    trades = pd.DataFrame(executed)
    if trades.empty:
        return {"trades": 0, "skip_counts": skip, "warning": "Zero trades: nothing to evaluate"}, trades
    pnl = trades["pnl_usd_per_oz"].to_numpy(dtype=float)
    wins = int(np.count_nonzero(pnl > 0))
    losses = int(np.count_nonzero(pnl < 0))
    positive = float(pnl[pnl > 0].sum())
    negative = float(-pnl[pnl < 0].sum())
    equity = np.r_[0.0, pnl.cumsum()]
    dd = equity - np.maximum.accumulate(equity)
    metrics = {
        "trades": int(len(pnl)), "wins": wins, "losses": losses, "win_rate": float(wins / len(pnl)),
        "profit_factor": float(positive / negative) if negative > 0 else None,
        "total_usd_per_oz": float(pnl.sum()), "max_dd_usd_per_oz": float(-dd.min()),
        "exit_reasons": trades["exit_reason"].value_counts().to_dict(), "skip_counts": skip,
    }
    return metrics, trades


def train_model(model, train_loader, val_loader, device, cfg):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    model.to(device)
    history = []
    best_state = None
    best_val = float("inf")
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            b = _to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(b["x"])
                loss = multitask_loss(output, b, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        val_metrics, _ = evaluate_loader(model, val_loader, device, cfg)
        val_loss = float(val_metrics["loss"])
        scheduler.step(val_loss)
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch:03d} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
        if np.isfinite(val_loss) and val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def prepare_base_frame(df, cfg):
    out = validate_ohlc(df)
    out = add_realized_features(out, cfg)
    out = add_future_rv_target(out, cfg)
    out = add_har_features(out, cfg)
    out = add_time_features(out)
    return out


def run_fold(base, fold, cfg, out_dir):
    """Same logic as the original run_fold, returns (metrics, trades, inference_df, work)."""
    fold_dir = out_dir / f"fold_{fold.fold_id:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_all = positions_between(base.index, fold.train_start, fold.train_end)
    val_all = positions_between(base.index, fold.val_start, fold.val_end)
    test_all = positions_between(base.index, fold.test_start, fold.test_end)
    train_pos = purge_positions(train_all, int(train_all.max()), cfg.horizon)
    val_pos = purge_positions(val_all, int(val_all.max()), cfg.horizon)
    test_pos = purge_positions(test_all, int(test_all.max()), cfg.horizon)
    work = base.copy()
    work["rv_hat"] = np.nan
    train_pred = prequential_train_rv_predictions(work, train_all, cfg)
    work.iloc[train_all, work.columns.get_loc("rv_hat")] = train_pred[train_all]
    final_har = HARLikeRVForecaster(cfg)
    final_har.fit(work, train_pos)
    work.iloc[val_all, work.columns.get_loc("rv_hat")] = final_har.predict_rv(work, val_all)
    work.iloc[test_all, work.columns.get_loc("rv_hat")] = final_har.predict_rv(work, test_all)
    work["log_rv_hat"] = np.log1p(work["rv_hat"].clip(lower=0.0) * cfg.rv_scale)
    work = add_path_labels(work, cfg)
    train_feature_rows = work.iloc[train_pos][MODEL_FEATURES].to_numpy(np.float64)
    ok = np.isfinite(train_feature_rows).all(axis=1)
    scaler = StandardScaler().fit(train_feature_rows[ok])
    all_feat = work[MODEL_FEATURES].to_numpy(np.float64)
    scaled = np.full_like(all_feat, np.nan, dtype=np.float64)
    valid_all = np.isfinite(all_feat).all(axis=1)
    scaled[valid_all] = scaler.transform(all_feat[valid_all])
    train_ds = SequenceDataset(scaled, work, train_pos, cfg.seq_len)
    val_ds = SequenceDataset(scaled, work, val_pos, cfg.seq_len)
    test_ds = SequenceDataset(scaled, work, test_pos, cfg.seq_len)
    inference_ds = InferenceSequenceDataset(scaled, test_all, cfg.seq_len)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, pin_memory=pin)
    inference_loader = DataLoader(inference_ds, batch_size=cfg.batch_size, shuffle=False, pin_memory=pin)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QuantformerMultiHead(
        n_features=len(MODEL_FEATURES), seq_len=cfg.seq_len, d_model=cfg.d_model, nhead=cfg.nhead,
        num_layers=cfg.num_layers, dim_feedforward=cfg.dim_feedforward, dropout=cfg.dropout,
    )
    model, history = train_model(model, train_loader, val_loader, device, cfg)
    test_metrics, _ = evaluate_loader(model, test_loader, device, cfg)
    inference_df = infer_all_signals(model, inference_loader, device)
    bt, trades = execution_backtest(inference_df, work, cfg, int(test_all.min()), int(test_all.max()))
    test_metrics["backtest"] = bt
    test_metrics["class_distribution_test"] = (
        work.iloc[test_ds.positions]["fp_class"].value_counts(normalize=True).sort_index().to_dict()
    )
    return test_metrics, trades, inference_df, work
