#!/usr/bin/env python3
"""
XAU/USD M5 research pipeline v2 (replaces the recovered Quantformer script).

What it does
------------
1. Loads an MT4/MT5 history export (date,time,open,high,low,close,tick_volume; BID prices).
2. Builds causal, scale-free features (everything known at the CLOSE of bar t, expressed in
   ATR / volatility units so 2019 gold at $1300 and 2026 gold at $4000+ look alike).
3. Labels every bar with the outcome of the EXACT trade the backtest would take
   (one simulator for labels and for the backtest -> no label/backtest mismatch):
     - signal at close of bar t, market entry at OPEN of t+1 (long at ask, short at bid),
     - fixed SL / TP placed at entry, distances = k * ATR(t),
     - per bar: open gap through SL -> fill at open (worse); open gap through TP -> TP;
       SL and TP inside one bar -> SL (pessimistic, OHLC cannot tell the order);
     - time stop after H bars at the close; spread + slippage + commission included.
   Label = net PnL in R (multiples of the initial risk).
4. Two LightGBM regressors (long / short) predict expected net R.
5. Model selection (barrier config, threshold, direction mode) ONLY on an expanding
   walk-forward inside the training period (test halves 2023H1 .. 2026Q1).
6. Final model trained on 2019-01-01 .. 2026-03-31 (purged), evaluated ONCE on
   2026-04-01 .. end of data. Baselines (random entries with identical exits) and cost
   sensitivity are reported next to the result.

Research code. Not execution code, not investment advice.

Usage
-----
  python xau_pipeline.py research --csv XAUUSD5.csv --out runs/v2
  python xau_pipeline.py signal   --csv XAUUSD5.csv --model runs/v2/final
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class Barrier:
    name: str
    sl_atr: float
    tp_atr: float
    horizon: int  # max holding, in bars (entry bar included)


DEFAULT_BARRIERS = [
    Barrier("sl1_tp1.5_h24", 1.0, 1.5, 24),
    Barrier("sl1_tp2_h36", 1.0, 2.0, 36),
    Barrier("sl1.5_tp1.5_h24", 1.5, 1.5, 24),
    Barrier("sl1.5_tp3_h48", 1.5, 3.0, 48),
    Barrier("sl2_tp2_h36", 2.0, 2.0, 36),
    Barrier("sl2_tp4_h72", 2.0, 4.0, 72),
]

# Wide stops / long holds, meant for Config.barrier_atr == "slow" (1-day average true range).
WIDE_BARRIERS = [
    Barrier("sl3_tp3_h72", 3.0, 3.0, 72),
    Barrier("sl3_tp6_h144", 3.0, 6.0, 144),
    Barrier("sl5_tp5_h144", 5.0, 5.0, 144),
    Barrier("sl5_tp10_h288", 5.0, 10.0, 288),
    Barrier("sl8_tp8_h288", 8.0, 8.0, 288),
    Barrier("sl8_tp16_h576", 8.0, 16.0, 576),
]
BARRIER_SETS = {"default": DEFAULT_BARRIERS, "wide": WIDE_BARRIERS}


@dataclass
class Config:
    data_start: str = "2019-01-01"
    train_end: str = "2026-04-01"        # exclusive: training = data_start .. 2026-03-31
    oos_end: Optional[str] = None        # None = until the end of the data
    bar_minutes: int = 5

    # Execution (USD per 1 oz; MT history prices are BID). Not broker quotes - set your own.
    spread_usd: float = 0.30
    slippage_usd: float = 0.05           # on market orders: entry, stop-loss, time-stop
    commission_usd_per_oz: float = 0.0   # round trip
    # Overnight financing, % of price per year, charged per calendar night held (>= 0 means you pay).
    swap_long_pct_year: float = 0.0
    swap_short_pct_year: float = 0.0

    atr_n: int = 14
    barrier_atr: str = "fast"            # "fast" = ATR(atr_n); "slow" = mean true range of last 288 bars
    htf_features: bool = False           # multi-day context features (needs ~45 days of warm-up)
    train_subsample: int = 1             # use every N-th bar for training (long, overlapping labels)
    model_lib: str = "lgb"               # "lgb" = LightGBM on CPU; "xgb_gpu" = XGBoost on CUDA
    session_gap_max_min: int = 90        # daily rollover break still counts as "same session"
    no_entry_hours: Tuple[int, ...] = (23, 0)   # server-time rollover: wide spreads
    friday_last_entry_hour: int = 19

    # Walk-forward used for model selection (all inside the training period).
    wf_first_test: str = "2023-01-01"
    wf_test_months: int = 6
    embargo_days: int = 2
    train_years: Optional[float] = None  # None = expanding window from data_start; else rolling N years

    thresholds: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
    side_modes: Tuple[str, ...] = ("both", "long", "short")
    min_wf_trades: int = 150
    min_frac_positive_folds: float = 0.6

    label_clip: float = 5.0
    lgb_params: Dict = field(default_factory=lambda: {
        "objective": "regression",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 1500,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "lambda_l2": 10.0,
        "max_bin": 255,
        "verbose": -1,
        "num_threads": 30,
        "seed": 42,
    })
    max_rounds: int = 1500
    early_stopping: int = 100
    seed: int = 42


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def load_csv(path: str | Path) -> pd.DataFrame:
    """MT4/MT5 export without header (date,time,o,h,l,c[,vol]) or CSV with a timestamp column."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline().strip()
    if first[:4].isdigit():
        ncol = len(first.split(","))
        names = ["date", "time", "open", "high", "low", "close", "volume"][:ncol]
        df = pd.read_csv(path, header=None, names=names)
        ts = pd.to_datetime(df.pop("date").str.replace("-", ".") + " " + df.pop("time"), format="%Y.%m.%d %H:%M")
    else:
        df = pd.read_csv(path)
        df.columns = [c.lower().strip("<>") for c in df.columns]
        tcol = "timestamp" if "timestamp" in df.columns else "time"
        ts = pd.to_datetime(df.pop(tcol))
    df.index = pd.DatetimeIndex(ts, name="time")
    if "volume" not in df.columns:
        df["volume"] = np.nan
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    bad = (df.high < df[["open", "close"]].max(axis=1)) | (df.low > df[["open", "close"]].min(axis=1)) | (df.low <= 0)
    if bad.any():
        print(f"[data] dropping {int(bad.sum())} invalid OHLC rows")
        df = df[~bad]

    # Drop a short trailing segment separated by a long hole (e.g. one stray bar months later).
    gaps = df.index.to_series().diff()
    big = np.flatnonzero(gaps.to_numpy() > np.timedelta64(4, "D"))
    if len(big) and len(df) - big[-1] < 288:
        print(f"[data] dropping {len(df) - big[-1]} stray trailing bar(s) after {df.index[big[-1] - 1]}")
        df = df.iloc[: big[-1]]
    return df


# -----------------------------------------------------------------------------
# Features (causal: only bars <= t)
# -----------------------------------------------------------------------------

def aux_features(df: pd.DataFrame, aux: pd.DataFrame, r_gold: pd.Series, prefix: str = "eur") -> Dict[str, pd.Series]:
    """Features from a second symbol of the same broker (same server clock), causal.

    Own-series features are computed on the aux bars and carried to the gold bar with the same
    timestamp (or the last aux bar at most 15 minutes older). Cross features use 5m log returns.
    """
    c, h, l = aux["close"], aux["high"], aux["low"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, adjust=False).mean()
    atr_day = tr.rolling(288, min_periods=200).mean()
    ra = np.log(c).diff()
    A: Dict[str, pd.Series] = {}
    for k in (1, 3, 6, 12, 48, 288):
        A[f"{prefix}_ret_{k}_atr"] = (c - c.shift(k)) / atr
    rv12 = ra.pow(2).rolling(12, min_periods=10).sum() / 12
    rv288 = ra.pow(2).rolling(288, min_periods=230).sum() / 288
    A[f"{prefix}_rv_ratio_12_288"] = np.log(rv12.clip(lower=1e-14)) - np.log(rv288.clip(lower=1e-14))
    A[f"{prefix}_atr_rel_day"] = np.log(atr / atr_day)
    for n in (50, 200):
        A[f"{prefix}_ema_dist_{n}"] = (c - c.ewm(span=n, adjust=False).mean()) / atr
    hh, ll = h.rolling(288, min_periods=144).max(), l.rolling(288, min_periods=144).min()
    A[f"{prefix}_chan_pos_288"] = (c - ll) / (hh - ll).replace(0, np.nan)
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    A[f"{prefix}_rsi_14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))

    tol = pd.Timedelta(minutes=15)
    out = {k: v.reindex(df.index, method="ffill", tolerance=tol) for k, v in A.items()}

    # Cross features on the gold clock. Only bars present in both series contribute.
    re = ra.reindex(df.index)
    for w in (288, 1440):
        out[f"{prefix}_corr_{w}"] = r_gold.rolling(w, min_periods=w // 2).corr(re)
    beta = r_gold.rolling(1440, min_periods=720).cov(re) / re.rolling(1440, min_periods=720).var().replace(0, np.nan)
    out[f"{prefix}_beta_1440"] = beta
    sig = r_gold.rolling(288, min_periods=230).std()
    for k in (3, 12, 48):
        resid = r_gold.rolling(k, min_periods=k).sum() - beta * re.rolling(k, min_periods=k).sum()
        out[f"{prefix}_resid_{k}"] = resid / (sig * math.sqrt(k))
    return out


def build_features(df: pd.DataFrame, cfg: Config, aux: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series]:
    o, h, l, c, v = (df[k] for k in ["open", "high", "low", "close", "volume"])
    idx = df.index
    gap_min = idx.to_series().diff().dt.total_seconds().div(60.0)
    same_session = (gap_min <= cfg.session_gap_max_min).fillna(False)

    prev_c = c.shift(1).where(same_session)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / cfg.atr_n, adjust=False).mean()
    atr_day = tr.rolling(288, min_periods=200).mean()

    r = np.log(c).diff().where(same_session)
    F: Dict[str, pd.Series] = {}

    for k in (1, 3, 6, 12, 24, 48, 96, 288):
        F[f"ret_{k}_atr"] = (c - c.shift(k)) / atr

    # Realized measures (the original RV / RS / BPV / jump / RQ family), ratio form.
    for w in (12, 48, 288):
        mp = int(0.8 * w)
        rv = r.pow(2).rolling(w, min_periods=mp).sum()
        F[f"log_rv_{w}"] = np.log(rv.clip(lower=1e-12) / w)
        if w == 48:
            rs_neg = r.pow(2).where(r < 0, 0.0).rolling(w, min_periods=mp).sum()
            bpv = (math.pi / 2) * (r.abs() * r.abs().shift(1)).rolling(w - 1, min_periods=mp).sum()
            rq = (w / 3.0) * r.pow(4).rolling(w, min_periods=mp).sum()
            F["down_share_48"] = rs_neg / rv.clip(lower=1e-12)
            F["jump_share_48"] = ((rv - bpv).clip(lower=0) / rv.clip(lower=1e-12))
            F["rq_ratio_48"] = np.log((rq / rv.pow(2).clip(lower=1e-24)).clip(lower=1e-6))
    F["rv_ratio_12_288"] = F["log_rv_12"] - F["log_rv_288"]
    F["rv_ratio_48_288"] = F["log_rv_48"] - F["log_rv_288"]
    F["ret_z_1"] = r / np.exp(0.5 * F["log_rv_288"])

    F["atr_rel_day"] = np.log(atr / atr_day)
    F["atr_pct"] = np.log(atr / c)
    F["atr_trend"] = np.log(atr / atr.shift(288))
    F["cost_atr"] = (cfg.spread_usd + 2 * cfg.slippage_usd + cfg.commission_usd_per_oz) / atr

    rng = (h - l).replace(0, np.nan)
    F["range_atr"] = (h - l) / atr
    F["body_range"] = (c - o) / rng
    F["upper_wick"] = (h - np.maximum(o, c)) / rng
    F["lower_wick"] = (np.minimum(o, c) - l) / rng
    F["range_atr_3"] = F["range_atr"].rolling(3).mean()

    for n in (12, 48, 288):
        hh = h.rolling(n, min_periods=n // 2).max()
        ll = l.rolling(n, min_periods=n // 2).min()
        F[f"chan_pos_{n}"] = (c - ll) / (hh - ll).replace(0, np.nan)
        F[f"dist_hh_{n}"] = (hh - c) / atr
        F[f"dist_ll_{n}"] = (c - ll) / atr

    for n in (20, 50, 200, 800):
        ema = c.ewm(span=n, adjust=False).mean()
        F[f"ema_dist_{n}"] = (c - ema) / atr
        if n in (20, 200):
            F[f"ema_slope_{n}"] = (ema - ema.shift(6)) / atr

    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    F["rsi_14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))

    if v.notna().any():
        F["vol_rel_day"] = np.log((v + 1) / (v.rolling(288, min_periods=100).median() + 1))
        F["vol_rel_1h"] = np.log((v + 1) / (v.rolling(12, min_periods=6).mean() + 1))
        F["vol_trend"] = np.log((v.rolling(12).mean() + 1) / (v.rolling(288, min_periods=100).mean() + 1))

    # Server-day structure (MT server time; NY close == 00:00 on GMT+2/+3 brokers).
    day = pd.Series(idx.normalize(), index=idx)
    day_open = o.groupby(day).transform("first")
    day_hi = h.groupby(day).cummax()
    day_lo = l.groupby(day).cummin()
    F["day_ret_atr"] = (c - day_open) / atr
    F["day_pos"] = (c - day_lo) / (day_hi - day_lo).replace(0, np.nan)
    F["day_range_atr"] = (day_hi - day_lo) / atr
    daily = df.groupby(day).agg(dh=("high", "max"), dl=("low", "min"), dc=("close", "last")).shift(1)
    pdh = day.map(daily["dh"])
    pdl = day.map(daily["dl"])
    pdc = day.map(daily["dc"])
    F["dist_pdh"] = (c - pdh) / atr
    F["dist_pdl"] = (c - pdl) / atr
    F["dist_pdc"] = (c - pdc) / atr

    minute = idx.hour * 60 + idx.minute
    F["tod_sin"] = pd.Series(np.sin(2 * np.pi * minute / 1440), index=idx)
    F["tod_cos"] = pd.Series(np.cos(2 * np.pi * minute / 1440), index=idx)
    F["hour"] = pd.Series(idx.hour, index=idx).astype(float)
    F["dow"] = pd.Series(idx.day_of_week, index=idx).astype(float)

    if cfg.htf_features:
        F["atr_day_pct"] = np.log(atr_day / c)
        F["cost_atr_day"] = (cfg.spread_usd + 2 * cfg.slippage_usd + cfg.commission_usd_per_oz) / atr_day
        for k in (576, 1440, 2880, 5760):  # ~2, 5, 10, 20 trading days
            F[f"ret_{k}_dvol"] = (c - c.shift(k)) / (atr_day * math.sqrt(k))
        for n in (1440, 5760):
            hh = h.rolling(n, min_periods=n // 2).max()
            ll = l.rolling(n, min_periods=n // 2).min()
            F[f"chan_pos_{n}"] = (c - ll) / (hh - ll).replace(0, np.nan)
            rv = r.pow(2).rolling(n, min_periods=n // 2).sum()
            F[f"rv_ratio_288_{n}"] = F["log_rv_288"] - np.log(rv.clip(lower=1e-12) / n)
        ema = c.ewm(span=3000, adjust=False).mean()
        F["ema_dist_3000_dvol"] = (c - ema) / (atr_day * math.sqrt(3000))
        F["ema_slope_3000_dvol"] = (ema - ema.shift(288)) / (atr_day * math.sqrt(288))

    if aux is not None:
        F.update(aux_features(df, aux, r))

    feats = pd.DataFrame(F, index=idx).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return feats, (atr_day if cfg.barrier_atr == "slow" else atr)


def load_aux(aux_csv: Optional[str], cfg: Config) -> Optional[pd.DataFrame]:
    if not aux_csv:
        return None
    aux = load_csv(aux_csv)
    return aux[aux.index >= pd.Timestamp(cfg.data_start) - pd.Timedelta(days=warmup_days(cfg))]


def warmup_days(cfg: Config) -> int:
    return 45 if cfg.htf_features else 10


def tradable_mask(index: pd.DatetimeIndex, atr: pd.Series, cfg: Config) -> np.ndarray:
    hour = index.hour
    ok = ~np.isin(hour, cfg.no_entry_hours)
    ok &= ~((index.day_of_week == 4) & (hour >= cfg.friday_last_entry_hour))
    ok &= index.day_of_week < 5
    ok &= np.isfinite(atr.to_numpy()) & (atr.to_numpy() > 0)
    return ok


# -----------------------------------------------------------------------------
# Trade simulator: used for BOTH labels and backtest
# -----------------------------------------------------------------------------

REASONS = np.array(["SL_GAP", "TP_GAP", "SL", "SL_BOTH", "TP", "TIME"])


def simulate_all(df: pd.DataFrame, atr: np.ndarray, side: int, b: Barrier, cfg: Config,
                 spread: Optional[float] = None, chunk: Optional[int] = None) -> pd.DataFrame:
    """Outcome of a trade signalled at the close of every bar t (entry at open t+1).

    BID OHLC. Long: buy at ask = open+spread (+slip), exits on bid quotes.
    Short: sell at bid = open (-slip), exits on ask quotes = bid+spread.
    TP is a limit order (no slippage, no price improvement); SL and time stop are market
    orders (slippage). Within a bar: open first, then SL before TP if both are touched.
    Swap is charged per calendar night between entry and exit (a weekend counts as 3).
    """
    spread = cfg.spread_usd if spread is None else spread
    slip, comm = cfg.slippage_usd, cfg.commission_usd_per_oz
    o, h, l, c = (df[k].to_numpy(np.float64) for k in ["open", "high", "low", "close"])
    n, H = len(o), b.horizon
    chunk = chunk or max(2_000, 4_000_000 // H)
    daynum = df.index.normalize().to_numpy().astype("datetime64[D]").astype(np.int64)
    swap_rate = (cfg.swap_long_pct_year if side == 1 else cfg.swap_short_pct_year) / 100.0 / 365.0
    out_pnl = np.full(n, np.nan)
    out_exit = np.full(n, -1, dtype=np.int64)
    out_reason = np.full(n, -1, dtype=np.int8)
    shift = 0.0 if side == 1 else spread  # quotes at which the position is closed
    jj = np.arange(H)

    for s in range(0, n, chunk):
        t = np.arange(s, min(s + chunk, n))
        e = t + 1
        valid = (e + H - 1 < n) & np.isfinite(atr[t]) & (atr[t] > 0)
        t, e = t[valid], e[valid]
        if len(t) == 0:
            continue
        ix = e[:, None] + jj[None, :]
        O, Hh, L, C = o[ix] + shift, h[ix] + shift, l[ix] + shift, c[ix] + shift
        if side == 1:
            entry = o[e] + spread + slip
            sl = (entry - b.sl_atr * atr[t])[:, None]
            tp = (entry + b.tp_atr * atr[t])[:, None]
            g_sl, g_tp, x_sl, x_tp = O <= sl, O >= tp, L <= sl, Hh >= tp
        else:
            entry = o[e] - slip
            sl = (entry + b.sl_atr * atr[t])[:, None]
            tp = (entry - b.tp_atr * atr[t])[:, None]
            g_sl, g_tp, x_sl, x_tp = O >= sl, O <= tp, Hh >= sl, L <= tp
        ev = g_sl | g_tp | x_sl | x_tp
        has = ev.any(axis=1)
        j = np.where(has, ev.argmax(axis=1), H - 1)
        r = np.arange(len(t))
        gs, gt, xs, xt = g_sl[r, j], g_tp[r, j], x_sl[r, j], x_tp[r, j]
        sl1, tp1 = sl[:, 0], tp[:, 0]
        sgn = -1.0 if side == 1 else 1.0  # slippage direction on exit
        reason = np.select([gs, gt, xs & xt, xs, xt], [0, 1, 3, 2, 4], default=5)
        exit_px = np.select(
            [gs, gt, xs, xt],
            [O[r, j] + sgn * slip, tp1, sl1 + sgn * slip, tp1],
            default=C[r, j] + sgn * slip,
        )
        pnl = side * (exit_px - entry) - comm - o[e] * swap_rate * (daynum[e + j] - daynum[e])
        out_pnl[t] = pnl
        out_exit[t] = e + j
        out_reason[t] = reason

    risk = b.sl_atr * atr
    return pd.DataFrame({"pnl": out_pnl, "R": out_pnl / risk, "exit_pos": out_exit, "reason": out_reason})


def simulate_one_reference(df: pd.DataFrame, t: int, side: int, atr_t: float, b: Barrier, cfg: Config) -> Tuple[float, int, str]:
    """Plain loop implementation, used only to cross-check simulate_all."""
    pnl, k, reason = _reference_no_swap(df, t, side, atr_t, b, cfg)
    nights = (df.index[k].normalize() - df.index[t + 1].normalize()).days
    rate = (cfg.swap_long_pct_year if side == 1 else cfg.swap_short_pct_year) / 100.0 / 365.0
    return pnl - float(df["open"].iloc[t + 1]) * rate * nights, k, reason


def _reference_no_swap(df: pd.DataFrame, t: int, side: int, atr_t: float, b: Barrier, cfg: Config) -> Tuple[float, int, str]:
    half_cost = cfg.spread_usd
    slip = cfg.slippage_usd
    e = t + 1
    o = df["open"].to_numpy()
    entry = o[e] + half_cost + slip if side == 1 else o[e] - slip
    sl = entry - side * b.sl_atr * atr_t
    tp = entry + side * b.tp_atr * atr_t
    sh = 0.0 if side == 1 else cfg.spread_usd
    for k in range(e, e + b.horizon):
        bo, bh, bl, bc = (float(df.iloc[k][x]) + sh for x in ["open", "high", "low", "close"])
        if side == 1:
            if bo <= sl:
                return bo - slip - entry - cfg.commission_usd_per_oz, k, "SL_GAP"
            if bo >= tp:
                return tp - entry - cfg.commission_usd_per_oz, k, "TP_GAP"
            if bl <= sl:
                return sl - slip - entry - cfg.commission_usd_per_oz, k, "SL_BOTH" if bh >= tp else "SL"
            if bh >= tp:
                return tp - entry - cfg.commission_usd_per_oz, k, "TP"
        else:
            if bo >= sl:
                return entry - (bo + slip) - cfg.commission_usd_per_oz, k, "SL_GAP"
            if bo <= tp:
                return entry - tp - cfg.commission_usd_per_oz, k, "TP_GAP"
            if bh >= sl:
                return entry - (sl + slip) - cfg.commission_usd_per_oz, k, "SL_BOTH" if bl <= tp else "SL"
            if bl <= tp:
                return entry - tp - cfg.commission_usd_per_oz, k, "TP"
    k = e + b.horizon - 1
    bc = float(df.iloc[k]["close"]) + sh
    px = bc - slip if side == 1 else bc + slip
    return side * (px - entry) - cfg.commission_usd_per_oz, k, "TIME"


# -----------------------------------------------------------------------------
# Backtest: one position at a time, greedy in time
# -----------------------------------------------------------------------------

def backtest(score_long: np.ndarray, score_short: np.ndarray, sim_long: pd.DataFrame, sim_short: pd.DataFrame,
             tradable: np.ndarray, start_pos: int, end_pos: int, threshold: float, side_mode: str) -> pd.DataFrame:
    """Signal at close of t if predicted E[R] > threshold; skip while a position is open.

    Decisions use ONLY score_long/score_short (model outputs at t). sim_* hold what happens
    after the order is sent; a new signal is allowed from the bar on which the previous
    trade exited (its close), so trades never overlap.
    """
    sl_ = np.where(side_mode in ("both", "long"), score_long, -np.inf)
    ss_ = np.where(side_mode in ("both", "short"), score_short, -np.inf)
    best = np.maximum(sl_, ss_)
    cand = np.flatnonzero(tradable & (best > threshold) & (np.arange(len(best)) >= start_pos)
                          & (np.arange(len(best)) <= end_pos))
    pl, ps = sim_long["pnl"].to_numpy(), sim_short["pnl"].to_numpy()
    xl, xs = sim_long["exit_pos"].to_numpy(), sim_short["exit_pos"].to_numpy()
    rows = []
    last_exit = -1
    for t in cand:
        if t < last_exit:
            continue
        side = 1 if sl_[t] >= ss_[t] else -1
        pnl, ex = (pl[t], xl[t]) if side == 1 else (ps[t], xs[t])
        if not np.isfinite(pnl) or ex < 0:
            continue  # trade would run past the end of the data
        rows.append((t, side, ex))
        last_exit = ex
    if not rows:
        return pd.DataFrame({k: pd.Series(dtype=float) for k in ["pos", "side", "exit_pos", "pnl", "R", "reason", "score"]})
    tr = pd.DataFrame(rows, columns=["pos", "side", "exit_pos"])
    long_m = tr.side == 1
    tr["pnl"] = np.where(long_m, pl[tr.pos], ps[tr.pos])
    tr["R"] = np.where(long_m, sim_long["R"].to_numpy()[tr.pos], sim_short["R"].to_numpy()[tr.pos])
    tr["reason"] = np.where(long_m, sim_long["reason"].to_numpy()[tr.pos], sim_short["reason"].to_numpy()[tr.pos])
    tr["score"] = np.where(long_m, score_long[tr.pos], score_short[tr.pos])
    return tr


def trade_stats(tr: pd.DataFrame) -> dict:
    if tr is None or len(tr) == 0:
        return {"trades": 0, "wins": 0, "losses": 0, "win_rate": None, "total_R": 0.0, "mean_R": None,
                "profit_factor": None, "max_dd_R": None, "sqn": None, "total_usd_per_oz": 0.0,
                "warning": "ZERO TRADES - nothing was tested"}
    R = tr["R"].to_numpy(float)
    pnl = tr["pnl"].to_numpy(float)
    eq = np.r_[0.0, np.cumsum(R)]
    dd = eq - np.maximum.accumulate(eq)
    gp, gl = R[R > 0].sum(), -R[R < 0].sum()
    sd = R.std(ddof=1) if len(R) > 1 else np.nan
    return {
        "trades": int(len(R)),
        "long_trades": int((tr.side == 1).sum()),
        "short_trades": int((tr.side == -1).sum()),
        "wins": int((R > 0).sum()),
        "losses": int((R < 0).sum()),
        "win_rate": float((R > 0).mean()),
        "total_R": float(R.sum()),
        "mean_R": float(R.mean()),
        "profit_factor": float(gp / gl) if gl > 0 else None,
        "max_dd_R": float(-dd.min()),
        "sqn": float(R.mean() / sd * math.sqrt(len(R))) if sd and np.isfinite(sd) and sd > 0 else None,
        "total_usd_per_oz": float(pnl.sum()),
        "exit_reasons": {str(REASONS[int(k)]): int(v) for k, v in tr["reason"].value_counts().items()},
        "warning": ("few trades - not statistically meaningful" if len(R) < 30 else None),
    }


def random_baseline_total_R(trades: pd.DataFrame, sim_long: pd.DataFrame, sim_short: pd.DataFrame,
                            tradable: np.ndarray, start_pos: int, end_pos: int, rng: np.random.Generator,
                            n_runs: int = 300) -> np.ndarray:
    """Total R of random entries on tradable bars: same trade count, side mix, exits and costs."""
    n = len(tradable)
    pos = np.flatnonzero(tradable[start_pos:end_pos + 1]) + start_pos
    p_long = float((trades.side == 1).mean()) if len(trades) else 0.5
    target_n = max(len(trades), 1)
    frac = min(1.0, target_n * 3 / max(len(pos), 1))
    out = []
    for _ in range(n_runs):
        is_long = rng.random(n) < p_long
        noise = np.full(n, -np.inf)
        noise[pos[rng.random(len(pos)) < frac]] = 1.0
        rt = backtest(np.where(is_long, noise, -np.inf), np.where(~is_long, noise, -np.inf),
                      sim_long, sim_short, tradable, start_pos, end_pos, 0.0, "both").head(target_n)
        out.append(float(rt.R.sum()) if len(rt) else 0.0)
    return np.array(out)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class XgbModel:
    """XGBoost booster behind the small part of the LightGBM Booster API this file uses."""

    def __init__(self, booster):
        self.booster = booster

    def predict(self, X: np.ndarray, num_iteration: Optional[int] = None) -> np.ndarray:
        import xgboost as xgb
        rng_ = (0, int(num_iteration)) if num_iteration else (0, 0)
        return self.booster.predict(xgb.DMatrix(X, nthread=8), iteration_range=rng_)

    def save_model(self, path: str) -> None:
        self.booster.save_model(path)

    def feature_importance(self, kind: str = "gain") -> np.ndarray:
        score = self.booster.get_score(importance_type="total_gain")
        return np.array([score.get(f"f{i}", 0.0) for i in range(self.booster.num_features())])


def xgb_params(cfg: Config) -> dict:
    """LightGBM settings translated to XGBoost (leaf-wise growth, same shrinkage and sampling)."""
    p = cfg.lgb_params
    return {
        "objective": "reg:squarederror", "eta": p["learning_rate"], "tree_method": "hist", "device": "cuda",
        "grow_policy": "lossguide", "max_leaves": p["num_leaves"], "max_depth": 0,
        "min_child_weight": p["min_data_in_leaf"] * p["bagging_fraction"],  # hessian is 1 per sampled row
        "colsample_bytree": p["feature_fraction"], "subsample": p["bagging_fraction"],
        "lambda": p["lambda_l2"], "max_bin": 256, "seed": p["seed"], "verbosity": 0, "nthread": 8,
    }


def fit_xgb(X: np.ndarray, y: np.ndarray, cfg: Config, rounds: Optional[int], holdout_frac: float,
            gap: int) -> Tuple[XgbModel, int]:
    import xgboost as xgb
    params = xgb_params(cfg)
    if rounds is not None:
        return XgbModel(xgb.train(params, xgb.QuantileDMatrix(X, y, max_bin=256), num_boost_round=rounds)), rounds
    cut = int(len(y) * (1 - holdout_frac))
    dtr = xgb.QuantileDMatrix(X[: cut - gap], y[: cut - gap], max_bin=256)
    dva = xgb.QuantileDMatrix(X[cut:], y[cut:], ref=dtr)
    booster = xgb.train(params, dtr, num_boost_round=cfg.max_rounds, evals=[(dva, "val")],
                        early_stopping_rounds=cfg.early_stopping, verbose_eval=False)
    return XgbModel(booster), max(int(booster.best_iteration) + 1, 20)


def load_model(path_stem: Path, lib: str):
    """path_stem without extension: LightGBM models are .txt, XGBoost models are .ubj."""
    if lib == "xgb_gpu":
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(str(path_stem.with_suffix(".ubj")))
        return XgbModel(booster)
    return lgb.Booster(model_file=str(path_stem.with_suffix(".txt")))


def model_path(path_stem: Path, lib: str) -> str:
    return str(path_stem.with_suffix(".ubj" if lib == "xgb_gpu" else ".txt"))


def fit_regressor(X: np.ndarray, y: np.ndarray, cfg: Config, rounds: Optional[int] = None,
                  holdout_frac: float = 0.1, gap: int = 300):
    """Time-ordered early stopping on the last `holdout_frac` of rows (purged by `gap`)."""
    y = np.clip(y, -cfg.label_clip, cfg.label_clip)
    if cfg.model_lib == "xgb_gpu":
        return fit_xgb(X, y, cfg, rounds, holdout_frac, gap)
    params = dict(cfg.lgb_params)
    if rounds is not None:
        booster = lgb.train(params, lgb.Dataset(X, y, free_raw_data=False), num_boost_round=rounds)
        return booster, rounds
    n = len(y)
    cut = int(n * (1 - holdout_frac))
    dtr = lgb.Dataset(X[: cut - gap], y[: cut - gap], free_raw_data=False)
    dva = lgb.Dataset(X[cut:], y[cut:], reference=dtr, free_raw_data=False)
    booster = lgb.train(params, dtr, num_boost_round=cfg.max_rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(cfg.early_stopping, verbose=False)])
    best = max(int(booster.best_iteration or 0), 20)
    return booster, best


# -----------------------------------------------------------------------------
# Research
# -----------------------------------------------------------------------------

def wf_windows(index: pd.DatetimeIndex, cfg: Config) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    out = []
    s = pd.Timestamp(cfg.wf_first_test)
    end = pd.Timestamp(cfg.train_end)
    while s < end:
        e = min(s + pd.DateOffset(months=cfg.wf_test_months), end)
        out.append((s, e))
        s = e
    return out


def train_window_start(test_start: pd.Timestamp, cfg: Config) -> pd.Timestamp:
    if cfg.train_years is None:
        return pd.Timestamp(cfg.data_start)
    return max(pd.Timestamp(cfg.data_start), test_start - pd.DateOffset(months=int(round(cfg.train_years * 12))))


def research(cfg: Config, csv: str, out_dir: Path, barriers: List[Barrier], wf_only: bool = False,
             force: str = "", aux_csv: Optional[str] = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_csv(csv)
    df = df[df.index >= pd.Timestamp(cfg.data_start) - pd.Timedelta(days=warmup_days(cfg))]  # warm-up for features
    if cfg.oos_end:
        df = df[df.index < pd.Timestamp(cfg.oos_end)]
    print(f"[data] {len(df):,} bars {df.index[0]} .. {df.index[-1]}")

    feats, atr_s = build_features(df, cfg, load_aux(aux_csv, cfg))
    atr = atr_s.to_numpy(np.float64)
    X_all = feats.to_numpy(np.float32)
    idx = df.index
    trad = tradable_mask(idx, atr_s, cfg) & (idx >= pd.Timestamp(cfg.data_start))
    feature_names = list(feats.columns)
    train_end = pd.Timestamp(cfg.train_end)
    oos_start_pos = int(np.searchsorted(idx, train_end))
    print(f"[data] features={len(feature_names)}  OOS starts at {idx[oos_start_pos]}  OOS bars={len(idx) - oos_start_pos:,}")

    # Simulator self-check against the plain loop implementation.
    rng = np.random.default_rng(cfg.seed)
    b0 = barriers[0]
    for side in (1, -1):
        sim = simulate_all(df, atr, side, b0, cfg)
        for t in rng.choice(np.flatnonzero(np.isfinite(sim.pnl.to_numpy())), 300, replace=False):
            ref_pnl, ref_exit, _ = simulate_one_reference(df, int(t), side, atr[t], b0, cfg)
            assert abs(ref_pnl - sim.pnl.iloc[t]) < 1e-6 and ref_exit == sim.exit_pos.iloc[t], (t, side)
    print("[check] vectorized simulator == reference loop on 600 random trades")

    windows = wf_windows(idx, cfg)
    print("[wf] test windows:", [(str(a.date()), str(b.date())) for a, b in windows])
    grid_rows = []
    best_iters: Dict[str, Dict[int, List[int]]] = {}
    sims: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    wf_trades: Dict[Tuple[str, float, str], List[pd.DataFrame]] = {}
    window_rows: List[dict] = []

    for b in barriers:
        simL = simulate_all(df, atr, 1, b, cfg)
        simS = simulate_all(df, atr, -1, b, cfg)
        sims[b.name] = (simL, simS)
        exit_time = np.where(simL.exit_pos.to_numpy() >= 0, simL.exit_pos.to_numpy(), len(idx) - 1)
        exit_ts = idx[np.clip(exit_time, 0, len(idx) - 1)]
        best_iters[b.name] = {1: [], -1: []}
        print(f"\n[barrier] {b.name}: base mean R long={np.nanmean(simL.R[trad]):+.4f} short={np.nanmean(simS.R[trad]):+.4f}")

        for (ws, we) in windows:
            train_rows = np.flatnonzero(trad & np.isfinite(simL.R.to_numpy()) & np.isfinite(simS.R.to_numpy())
                                        & (exit_ts < ws - pd.Timedelta(days=cfg.embargo_days))
                                        & (idx >= train_window_start(ws, cfg)))[::cfg.train_subsample]
            ws_pos, we_pos = int(np.searchsorted(idx, ws)), int(np.searchsorted(idx, we)) - 1
            win_trad = trad[ws_pos:we_pos + 1]
            window_rows.append({
                "barrier": b.name, "window": str(ws.date()),
                "gold_move_pct": float(df.close.iloc[we_pos] / df.close.iloc[ws_pos] - 1) * 100,
                "base_mean_R_long": float(np.nanmean(simL.R.to_numpy()[ws_pos:we_pos + 1][win_trad])),
                "base_mean_R_short": float(np.nanmean(simS.R.to_numpy()[ws_pos:we_pos + 1][win_trad])),
                "train_rows": int(len(train_rows)),
            })
            scores = {}
            for side, sim in ((1, simL), (-1, simS)):
                model, it = fit_regressor(X_all[train_rows], sim.R.to_numpy()[train_rows], cfg,
                                          gap=max(300, 2 * b.horizon // cfg.train_subsample))
                best_iters[b.name][side].append(it)
                sc = np.full(len(idx), -np.inf)
                sc[ws_pos:we_pos + 1] = model.predict(X_all[ws_pos:we_pos + 1], num_iteration=it)
                scores[side] = sc
            for th in cfg.thresholds:
                for mode in cfg.side_modes:
                    tr = backtest(scores[1], scores[-1], simL, simS, trad, ws_pos, we_pos, th, mode)
                    tr["window"] = str(ws.date())
                    wf_trades.setdefault((b.name, th, mode), []).append(tr)
            st = trade_stats(backtest(scores[1], scores[-1], simL, simS, trad, ws_pos, we_pos, 0.1, "both"))
            print(f"  wf {ws.date()}..{we.date()} train_rows={len(train_rows):,} iters L/S="
                  f"{best_iters[b.name][1][-1]}/{best_iters[b.name][-1][-1]}  th=0.1 both: "
                  f"n={st['trades']} meanR={st['mean_R'] if st['mean_R'] is None else round(st['mean_R'], 3)} "
                  f"totR={st['total_R']:.1f}", flush=True)

    for (bname, th, mode), parts in wf_trades.items():
        allt = pd.concat(parts, ignore_index=True)
        st = trade_stats(allt)
        per_win = [p["R"].sum() for p in parts]
        grid_rows.append({
            "barrier": bname, "threshold": th, "side_mode": mode,
            "trades": st["trades"], "mean_R": st["mean_R"], "total_R": st["total_R"], "win_rate": st["win_rate"],
            "profit_factor": st["profit_factor"], "max_dd_R": st["max_dd_R"], "sqn": st["sqn"],
            "frac_windows_positive": float(np.mean([x > 0 for x in per_win])),
            "worst_window_R": float(np.min(per_win)),
            "per_window_R": [round(float(x), 1) for x in per_win],
        })
    grid = pd.DataFrame(grid_rows).sort_values("sqn", ascending=False, na_position="last")
    grid.to_csv(out_dir / "wf_grid.csv", index=False)
    pd.DataFrame(window_rows).to_csv(out_dir / "wf_windows.csv", index=False)
    (out_dir / "wf_iters.json").write_text(json.dumps({k: {str(s_): v for s_, v in d.items()}
                                                       for k, d in best_iters.items()}), encoding="utf-8")
    all_wf = []
    for (bname, th, mode), parts in wf_trades.items():
        for p in parts:
            if len(p):
                all_wf.append(p.assign(barrier=bname, threshold=th, side_mode=mode))
    if all_wf:
        pd.concat(all_wf, ignore_index=True).to_csv(out_dir / "wf_trades.csv.gz", index=False)

    ok = grid[(grid.trades >= cfg.min_wf_trades) & (grid.frac_windows_positive >= cfg.min_frac_positive_folds)
              & (grid.mean_R > 0)]
    robust = len(ok) > 0
    chosen = (ok if robust else grid.dropna(subset=["sqn"])).iloc[0]
    print("\n[wf] top 15 by SQN (walk-forward inside training period only):")
    print(grid.head(15).to_string(index=False))
    print(f"\n[select] {'ROBUST' if robust else 'NO ROBUST CONFIG - using best SQN anyway'}: "
          f"{chosen.barrier} th={chosen.threshold} mode={chosen.side_mode}")
    if force:  # configuration fixed by an external, pre-registered selection
        fb, fth, fmode = force.split(",")
        chosen = grid[(grid.barrier == fb) & np.isclose(grid.threshold, float(fth)) & (grid.side_mode == fmode)].iloc[0]
        robust = True
        print(f"[select] FORCED: {fb} th={fth} mode={fmode}")
    if wf_only:
        return {"robust": robust, "chosen": chosen.to_dict()}

    # ---------------- final model: 2019 .. 2026-03-31, evaluated once on OOS ----------------
    b = next(x for x in barriers if x.name == chosen.barrier)
    simL, simS = sims[b.name]
    exit_pos = simL.exit_pos.to_numpy()
    exit_ts = idx[np.clip(np.where(exit_pos >= 0, exit_pos, len(idx) - 1), 0, len(idx) - 1)]
    exit_ts_s = idx[np.clip(np.where(simS.exit_pos >= 0, simS.exit_pos, len(idx) - 1), 0, len(idx) - 1)]
    train_rows = np.flatnonzero(trad & np.isfinite(simL.R.to_numpy()) & np.isfinite(simS.R.to_numpy())
                                & (exit_ts < train_end) & (exit_ts_s < train_end)
                                & (idx >= train_window_start(train_end, cfg)))[::cfg.train_subsample]
    final_dir = out_dir / "final"
    final_dir.mkdir(exist_ok=True)
    scores = {}
    for side, sim in ((1, simL), (-1, simS)):
        rounds = int(np.median(best_iters[b.name][side]))
        model, _ = fit_regressor(X_all[train_rows], sim.R.to_numpy()[train_rows], cfg, rounds=rounds)
        model.save_model(model_path(final_dir / f"model_{'long' if side == 1 else 'short'}", cfg.model_lib))
        sc = np.full(len(idx), -np.inf)
        sc[oos_start_pos:] = model.predict(X_all[oos_start_pos:])
        scores[side] = sc
        imp = pd.Series(model.feature_importance("gain"), index=feature_names).sort_values(ascending=False)
        imp.to_csv(final_dir / f"importance_{'long' if side == 1 else 'short'}.csv")
    print(f"[final] trained on {len(train_rows):,} rows {idx[train_rows[0]]} .. {idx[train_rows[-1]]}")

    th, mode = float(chosen.threshold), str(chosen.side_mode)
    end_pos = len(idx) - 1
    oos_tr = backtest(scores[1], scores[-1], simL, simS, trad, oos_start_pos, end_pos, th, mode)
    oos_stats = trade_stats(oos_tr)

    # Trade log with prices/times for inspection.
    if len(oos_tr):
        e = oos_tr.pos.to_numpy() + 1
        oos_tr["signal_time"] = idx[oos_tr.pos]
        oos_tr["entry_time"] = idx[e]
        oos_tr["exit_time"] = idx[oos_tr.exit_pos]
        oos_tr["direction"] = np.where(oos_tr.side == 1, "LONG", "SHORT")
        o = df.open.to_numpy()
        oos_tr["entry_price"] = np.where(oos_tr.side == 1, o[e] + cfg.spread_usd + cfg.slippage_usd, o[e] - cfg.slippage_usd)
        a = atr[oos_tr.pos]
        oos_tr["stop_loss"] = oos_tr.entry_price - oos_tr.side * b.sl_atr * a
        oos_tr["take_profit"] = oos_tr.entry_price + oos_tr.side * b.tp_atr * a
        oos_tr["exit_reason"] = REASONS[oos_tr.reason.to_numpy().astype(int)]
        oos_tr["bars_held"] = oos_tr.exit_pos - e + 1
        oos_tr.drop(columns=["reason"]).to_csv(out_dir / "oos_trades.csv", index=False)
        monthly = oos_tr.groupby(oos_tr.signal_time.dt.to_period("M")).agg(
            trades=("R", "size"), total_R=("R", "sum"), mean_R=("R", "mean"), win_rate=("R", lambda x: (x > 0).mean()),
            usd_per_oz=("pnl", "sum"))
        monthly.to_csv(out_dir / "oos_monthly.csv")
        print("\n[oos] monthly:\n" + monthly.to_string())

    rand_tot = random_baseline_total_R(oos_tr, simL, simS, trad, oos_start_pos, end_pos, rng)
    pct = float((rand_tot < oos_stats["total_R"]).mean()) if len(oos_tr) else None

    # Cost sensitivity on the same OOS signals (model & threshold fixed).
    cost_sens = {}
    for sp in (0.0, 0.15, 0.30, 0.50, 0.80):
        sL = simulate_all(df, atr, 1, b, cfg, spread=sp)
        sS = simulate_all(df, atr, -1, b, cfg, spread=sp)
        st = trade_stats(backtest(scores[1], scores[-1], sL, sS, trad, oos_start_pos, end_pos, th, mode))
        cost_sens[f"spread_{sp:.2f}"] = {k: st[k] for k in ("trades", "total_R", "mean_R", "win_rate", "profit_factor", "total_usd_per_oz")}

    # Threshold sensitivity on OOS (reported, NOT used for selection).
    th_sens = {}
    for t2 in cfg.thresholds:
        st = trade_stats(backtest(scores[1], scores[-1], simL, simS, trad, oos_start_pos, end_pos, t2, mode))
        th_sens[str(t2)] = {k: st[k] for k in ("trades", "total_R", "mean_R", "win_rate")}

    summary = {
        "config": {k: v for k, v in asdict(cfg).items() if k != "lgb_params"},
        "chosen": {"barrier": asdict(b), "threshold": th, "side_mode": mode, "robust_in_wf": robust,
                   "wf_row": {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                              for k, v in chosen.to_dict().items()}},
        "final_train_rows": int(len(train_rows)),
        "oos_period": [str(idx[oos_start_pos]), str(idx[-1])],
        "oos": oos_stats,
        "oos_random_baseline": {"mean_total_R": float(rand_tot.mean()), "p95_total_R": float(np.quantile(rand_tot, 0.95)),
                                "strategy_percentile": pct},
        "oos_cost_sensitivity": cost_sens,
        "oos_threshold_sensitivity_NOT_FOR_SELECTION": th_sens,
        "gold_oos_move_usd": float(df.close.iloc[-1] - df.close.iloc[oos_start_pos]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    meta = {"feature_names": feature_names, "barrier": asdict(b), "threshold": th, "side_mode": mode,
            "uses_aux": aux_csv is not None,
            "config": {k: v for k, v in asdict(cfg).items() if k != "lgb_params"}}
    (final_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("\n[oos] " + json.dumps(summary["oos"], indent=1, default=str))
    print("[oos] random baseline:", summary["oos_random_baseline"])
    print("[oos] cost sensitivity:", json.dumps(cost_sens, indent=1))
    return summary


# -----------------------------------------------------------------------------
# Frozen-model evaluation on new data (no retraining, no re-selection)
# -----------------------------------------------------------------------------

def _load_frozen(model_dir: Path):
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    cfg = Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["config"].items()})
    b = Barrier(**meta["barrier"])
    ml = load_model(model_dir / "model_long", cfg.model_lib)
    ms = load_model(model_dir / "model_short", cfg.model_lib)
    return meta, cfg, b, ml, ms


def evaluate_frozen(csv: str, model_dir: Path, start: str, end: Optional[str], out_dir: Path,
                    spread_usd: Optional[float] = None, aux_csv: Optional[str] = None) -> dict:
    """Run saved models + saved threshold/side mode on [start, end). Features are computed from
    the same data_start as in training so slow EMAs match exactly."""
    meta, cfg, b, ml, ms = _load_frozen(model_dir)
    if spread_usd is not None:
        cfg.spread_usd = spread_usd
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_csv(csv)
    df = df[df.index >= pd.Timestamp(cfg.data_start) - pd.Timedelta(days=warmup_days(cfg))]
    if end:
        df = df[df.index < pd.Timestamp(end)]
    if meta.get("uses_aux") and not aux_csv:
        raise ValueError("this model was trained with a second symbol: pass --aux-csv")
    feats, atr_s = build_features(df, cfg, load_aux(aux_csv, cfg))
    atr = atr_s.to_numpy(np.float64)
    idx = df.index
    trad = tradable_mask(idx, atr_s, cfg) & (idx >= pd.Timestamp(cfg.data_start))
    s_pos, e_pos = int(np.searchsorted(idx, pd.Timestamp(start))), len(idx) - 1
    X = feats[meta["feature_names"]].to_numpy(np.float32)
    scores = {}
    for side, m in ((1, ml), (-1, ms)):
        sc = np.full(len(idx), -np.inf)
        sc[s_pos:] = m.predict(X[s_pos:])
        scores[side] = sc
    th, mode = meta["threshold"], meta["side_mode"]
    simL, simS = simulate_all(df, atr, 1, b, cfg), simulate_all(df, atr, -1, b, cfg)
    tr = backtest(scores[1], scores[-1], simL, simS, trad, s_pos, e_pos, th, mode)
    st = trade_stats(tr)
    rand = random_baseline_total_R(tr, simL, simS, trad, s_pos, e_pos, np.random.default_rng(cfg.seed))
    res = {
        "model": str(model_dir), "barrier": asdict(b), "threshold": th, "side_mode": mode,
        "spread_usd": cfg.spread_usd, "period": [str(idx[s_pos]), str(idx[e_pos])],
        "gold_move_usd": float(df.close.iloc[e_pos] - df.close.iloc[s_pos]),
        "stats": st,
        "random_baseline": {"mean_total_R": float(rand.mean()), "p05_total_R": float(np.quantile(rand, 0.05)),
                            "p95_total_R": float(np.quantile(rand, 0.95)),
                            "strategy_percentile": float((rand < st["total_R"]).mean()) if len(tr) else None},
    }
    if len(tr):
        tr["signal_time"] = idx[tr.pos.astype(int)]
        tr["exit_time"] = idx[tr.exit_pos.astype(int)]
        tr["direction"] = np.where(tr.side == 1, "LONG", "SHORT")
        tr["exit_reason"] = REASONS[tr.reason.to_numpy().astype(int)]
        tr.drop(columns=["reason"]).to_csv(out_dir / "trades.csv", index=False)
        monthly = tr.groupby(tr.signal_time.dt.to_period("M")).agg(
            trades=("R", "size"), total_R=("R", "sum"), mean_R=("R", "mean"),
            win_rate=("R", lambda x: (x > 0).mean()), usd_per_oz=("pnl", "sum"))
        res["monthly"] = {str(k): v for k, v in monthly.round(4).to_dict("index").items()}
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


# -----------------------------------------------------------------------------
# Live-style signal for the last closed bar
# -----------------------------------------------------------------------------

def latest_signal(csv: str, model_dir: Path, aux_csv: Optional[str] = None) -> dict:
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    cfg = Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in meta["config"].items()})
    b = Barrier(**meta["barrier"])
    df = load_csv(csv).iloc[-(20_000 if cfg.htf_features else 5000):]
    if meta.get("uses_aux") and not aux_csv:
        raise ValueError("this model was trained with a second symbol: pass --aux-csv")
    aux = load_csv(aux_csv) if aux_csv else None
    feats, atr_s = build_features(df, cfg, None if aux is None else aux[aux.index >= df.index[0]])
    x = feats[meta["feature_names"]].to_numpy(np.float32)[-1:]
    sl = load_model(model_dir / "model_long", cfg.model_lib).predict(x)[0]
    ss = load_model(model_dir / "model_short", cfg.model_lib).predict(x)[0]
    trad = bool(tradable_mask(df.index[-1:], atr_s.iloc[-1:], cfg)[0])
    mode, th = meta["side_mode"], meta["threshold"]
    sl_ = sl if mode in ("both", "long") else -np.inf
    ss_ = ss if mode in ("both", "short") else -np.inf
    side = 0
    if trad and max(sl_, ss_) > th:
        side = 1 if sl_ >= ss_ else -1
    a = float(atr_s.iloc[-1])
    ref = float(df.close.iloc[-1])
    res = {"bar_time": str(df.index[-1]), "close": ref, "atr": a, "pred_R_long": float(sl), "pred_R_short": float(ss),
           "tradable_hour": trad, "signal": {1: "LONG", -1: "SHORT", 0: "FLAT"}[side]}
    if side:
        res["approx_stop_loss"] = ref - side * b.sl_atr * a
        res["approx_take_profit"] = ref + side * b.tp_atr * a
        res["max_hold_bars"] = b.horizon
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("research")
    r.add_argument("--csv", required=True)
    r.add_argument("--out", default="runs/v2")
    r.add_argument("--spread-usd", type=float, default=0.30)
    r.add_argument("--slippage-usd", type=float, default=0.05)
    r.add_argument("--commission-usd-per-oz", type=float, default=0.0)
    r.add_argument("--train-end", default="2026-04-01", help="exclusive; OOS starts here")
    r.add_argument("--data-start", default="2019-01-01")
    r.add_argument("--wf-first-test", default="2023-01-01")
    r.add_argument("--barriers", default="", help="comma-separated barrier names (default: all)")
    r.add_argument("--train-years", type=float, default=None, help="rolling training window; default expanding")
    r.add_argument("--wf-only", action="store_true", help="walk-forward grid only, no final model / OOS")
    r.add_argument("--num-threads", type=int, default=30)
    r.add_argument("--barrier-set", choices=sorted(BARRIER_SETS), default="default")
    r.add_argument("--barrier-atr", choices=["fast", "slow"], default="fast")
    r.add_argument("--htf-features", action="store_true")
    r.add_argument("--train-subsample", type=int, default=1)
    r.add_argument("--swap-long-pct-year", type=float, default=0.0)
    r.add_argument("--swap-short-pct-year", type=float, default=0.0)
    r.add_argument("--thresholds", default="", help="comma-separated expected-R thresholds")
    r.add_argument("--force", default="", help="skip selection: barrier,threshold,side_mode")
    r.add_argument("--aux-csv", default=None, help="second symbol (e.g. EURUSD M5, same broker) for cross features")
    r.add_argument("--model-lib", choices=["lgb", "xgb_gpu"], default="lgb", help="xgb_gpu = XGBoost on CUDA")
    s = sub.add_parser("signal")
    s.add_argument("--csv", required=True)
    s.add_argument("--model", default="runs/v2/final")
    s.add_argument("--aux-csv", default=None)
    ev = sub.add_parser("evaluate", help="frozen saved model on a new period (no retraining)")
    ev.add_argument("--csv", required=True)
    ev.add_argument("--model", default="runs/v2/final")
    ev.add_argument("--start", required=True)
    ev.add_argument("--end", default=None, help="exclusive")
    ev.add_argument("--out", required=True)
    ev.add_argument("--spread-usd", type=float, default=None)
    ev.add_argument("--aux-csv", default=None)
    a = p.parse_args()
    if a.cmd == "evaluate":
        print(json.dumps(evaluate_frozen(a.csv, Path(a.model), a.start, a.end, Path(a.out), a.spread_usd, a.aux_csv),
                         indent=2, default=str))
    elif a.cmd == "research":
        cfg = Config(spread_usd=a.spread_usd, slippage_usd=a.slippage_usd, commission_usd_per_oz=a.commission_usd_per_oz,
                     train_end=a.train_end, data_start=a.data_start, wf_first_test=a.wf_first_test,
                     train_years=a.train_years, barrier_atr=a.barrier_atr, htf_features=a.htf_features,
                     train_subsample=a.train_subsample, swap_long_pct_year=a.swap_long_pct_year,
                     swap_short_pct_year=a.swap_short_pct_year, model_lib=a.model_lib)
        if a.thresholds:
            cfg.thresholds = tuple(float(x) for x in a.thresholds.split(","))
        cfg.lgb_params["num_threads"] = a.num_threads
        names = [x for x in a.barriers.split(",") if x]
        barriers = [b for b in BARRIER_SETS[a.barrier_set] if not names or b.name in names]
        research(cfg, a.csv, Path(a.out), barriers, wf_only=a.wf_only, force=a.force, aux_csv=a.aux_csv)
    else:
        print(json.dumps(latest_signal(a.csv, Path(a.model), a.aux_csv), indent=2))


if __name__ == "__main__":
    main()
