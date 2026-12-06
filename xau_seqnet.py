#!/usr/bin/env python3
"""
XAU/USD M5 sequence network on the GPU - walk-forward test under the same protocol as xau_pipeline.py.

One network per walk-forward window (ensemble of a few seeds) reads
  - the last SEQ_LEN bars (scale-free per-bar features), and
  - the context features of the last bar (everything xau_pipeline.build_features produces),
and predicts the expected net R of a long and of a short trade for every exit configuration at once.
Labels and the backtest come from xau_pipeline.simulate_all / backtest, so costs and exit rules are
identical to the tree models. Output files have the same layout as `xau_pipeline.py research --wf-only`
(wf_trades.csv.gz, wf_windows.csv, wf_grid.csv), one folder per barrier set: OUT/narrow and OUT/wide.

Usage
-----
  python xau_seqnet.py --csv "XAUUSD5 (1).csv" --out runs/v5_seqnet --data-start 2015-01-01 --wf-first-test 2018-01-01
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import xau_pipeline as xp

SEQ_COLS = [
    "ret_1_atr", "range_atr", "body_range", "upper_wick", "lower_wick", "ret_z_1",
    "vol_rel_day", "vol_rel_1h", "tod_sin", "tod_cos",
    "atr_rel_day", "rsi_14", "chan_pos_48", "ema_dist_50", "rv_ratio_12_288",
]  # + "gap" (log time since previous bar) added below = 16 per-bar inputs

NARROW_THRESHOLDS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
WIDE_THRESHOLDS = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20)
SIDE_MODES = ("both", "long", "short")


class SeqNet(nn.Module):
    def __init__(self, n_seq: int, n_ctx: int, n_out: int, seq_len: int, d: int = 128, layers: int = 3,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(n_seq, d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.ctx = nn.Sequential(nn.Linear(n_ctx, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_out))

    def forward(self, seq: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        z = self.norm(self.enc(self.inp(seq) + self.pos))
        # last bar = "now"; mean = what the whole window looked like
        return self.head(torch.cat([z[:, -1], z.mean(dim=1), self.ctx(ctx)], dim=1))


def standardize(raw: torch.Tensor, train_rows: torch.Tensor) -> torch.Tensor:
    """z-score with TRAIN-only statistics, clip to +-6, missing -> 0 (the train mean)."""
    tr = raw[train_rows]
    mean = torch.nanmean(tr, dim=0)
    var = torch.nanmean((tr - mean) ** 2, dim=0)
    z = (raw - mean) / var.sqrt().clamp_min(1e-6)
    return torch.nan_to_num(z.clamp(-6, 6), nan=0.0)


def gather_seq(xseq: torch.Tensor, pos: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return xseq[pos[:, None] + offsets[None, :]]


def train_one(xseq, xctx, y, y_mean, y_std, train_rows, val_rows, args, seed: int, device) -> Tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqNet(xseq.shape[1], xctx.shape[1], y.shape[1], args.seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total = steps_per_epoch * args.epochs
    warm = min(300, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    offsets = torch.arange(-(args.seq_len - 1), 1, device=device)
    yz = (y - y_mean) / y_std  # NaN where the label does not exist

    def run_val() -> float:
        model.eval()
        se, cnt = 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(val_rows), 8192):
                p = val_rows[i:i + 8192]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(gather_seq(xseq, p, offsets), xctx[p]).float()
                t = yz[p]
                m = torch.isfinite(t)
                se += float(((out - torch.nan_to_num(t)) ** 2 * m).sum())
                cnt += float(m.sum())
        return se / max(cnt, 1.0)

    best, best_state, stale, hist = float("inf"), None, 0, []
    for epoch in range(args.epochs):
        model.train()
        perm = train_rows[torch.randperm(len(train_rows), device=device)]
        for i in range(0, len(perm), args.batch):
            p = perm[i:i + args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(gather_seq(xseq, p, offsets), xctx[p]).float()
            t = yz[p]
            m = torch.isfinite(t)
            loss = (F.huber_loss(out, torch.nan_to_num(t), delta=2.0, reduction="none") * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        v = run_val()
        hist.append(round(v, 5))
        if v < best - 1e-5:
            best, stale = v, 0
            best_state = {k: t_.detach().clone() for k, t_ in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    # val MSE of "always predict the train mean" in the same standardized units, for reference
    tv = yz[val_rows]
    base = float(torch.nanmean(tv ** 2))
    return model, {"val_mse": best, "val_mse_mean_only": base, "val_gain_pct": 100 * (1 - best / base),
                   "epochs": len(hist), "history": hist}


def predict(model, xseq, xctx, rows, y_mean, y_std, args, device) -> np.ndarray:
    offsets = torch.arange(-(args.seq_len - 1), 1, device=device)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(rows), 8192):
            p = rows[i:i + 8192]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(gather_seq(xseq, p, offsets), xctx[p]).float()
            outs.append((out * y_std + y_mean).cpu().numpy())
    return np.concatenate(outs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-start", default="2015-01-01")
    ap.add_argument("--wf-first-test", default="2018-01-01")
    ap.add_argument("--train-end", default="2026-04-01")
    ap.add_argument("--seq-len", type=int, default=96)
    ap.add_argument("--subsample", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    out_dir = Path(a.out)
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}", flush=True)

    base_kw = dict(data_start=a.data_start, train_end=a.train_end, wf_first_test=a.wf_first_test, htf_features=True)
    cfg_n = xp.Config(**base_kw)
    cfg_w = xp.Config(**base_kw, barrier_atr="slow", swap_long_pct_year=6.0, swap_short_pct_year=1.0)

    df = xp.load_csv(a.csv)
    df = df[(df.index >= pd.Timestamp(a.data_start) - pd.Timedelta(days=xp.warmup_days(cfg_n)))
            & (df.index < pd.Timestamp(a.train_end))]
    idx = df.index
    n = len(df)
    print(f"[data] {n:,} bars {idx[0]} .. {idx[-1]}", flush=True)
    feats, atr_fast = xp.build_features(df, cfg_n)
    _, atr_slow = xp.build_features(df, cfg_w)
    gap = np.log1p(idx.to_series().diff().dt.total_seconds().div(300.0).fillna(1.0).clip(upper=1000).to_numpy())
    seq_raw = np.column_stack([feats[SEQ_COLS].to_numpy(np.float32), gap.astype(np.float32)])
    ctx_raw = feats.to_numpy(np.float32)

    sets = {
        "narrow": (cfg_n, xp.DEFAULT_BARRIERS, atr_fast, NARROW_THRESHOLDS),
        "wide": (cfg_w, xp.WIDE_BARRIERS, atr_slow, WIDE_THRESHOLDS),
    }
    targets: List[Tuple[str, str, int]] = []      # (set, barrier, side)
    sims: Dict[Tuple[str, str], Tuple[pd.DataFrame, pd.DataFrame]] = {}
    trad: Dict[str, np.ndarray] = {}
    ycols = []
    t0 = time.time()
    for sname, (cfg, barriers, atr_s, _) in sets.items():
        trad[sname] = xp.tradable_mask(idx, atr_s, cfg) & (idx >= pd.Timestamp(a.data_start))
        for b in barriers:
            sl_ = xp.simulate_all(df, atr_s.to_numpy(np.float64), 1, b, cfg)
            ss_ = xp.simulate_all(df, atr_s.to_numpy(np.float64), -1, b, cfg)
            sims[(sname, b.name)] = (sl_, ss_)
            for side, sim in ((1, sl_), (-1, ss_)):
                targets.append((sname, b.name, side))
                ycols.append(np.clip(sim.R.to_numpy(np.float32), -cfg.label_clip, cfg.label_clip))
    y_np = np.column_stack(ycols)
    max_h = max(b.horizon for _, bs, _, _ in sets.values() for b in bs)
    print(f"[labels] {len(targets)} targets, simulated in {time.time() - t0:.0f}s", flush=True)

    xseq_raw = torch.from_numpy(seq_raw).to(device)
    xctx_raw = torch.from_numpy(ctx_raw).to(device)
    y = torch.from_numpy(y_np).to(device)
    any_trad = trad["narrow"] | trad["wide"]
    all_finite_y = np.isfinite(y_np).all(axis=1)
    pos_all = np.arange(n)
    windows = xp.wf_windows(idx, cfg_n)
    print("[wf] windows:", [str(w[0].date()) for w in windows], flush=True)

    wf_trades: Dict[str, List[pd.DataFrame]] = {s: [] for s in sets}
    window_rows: Dict[str, List[dict]] = {s: [] for s in sets}
    diag = []
    for ws, we in windows:
        ws_pos, we_pos = int(np.searchsorted(idx, ws)), int(np.searchsorted(idx, we)) - 1
        tag = str(ws.date())
        pred_file = out_dir / "preds" / f"{tag}.npy"
        # every label used for training must be fully resolved before the test window (minus embargo)
        cut_pos = int(np.searchsorted(idx, ws - pd.Timedelta(days=cfg_n.embargo_days))) - max_h - 2
        rows = pos_all[(pos_all >= a.seq_len) & (pos_all < cut_pos) & any_trad & all_finite_y][::a.subsample]
        test_rows = np.arange(ws_pos, we_pos + 1)
        if pred_file.exists():
            pred = np.load(pred_file)
            print(f"[wf] {tag}: loaded saved predictions", flush=True)
        else:
            t1 = time.time()
            n_val = int(len(rows) * 0.1)
            tr_rows = torch.from_numpy(rows[: len(rows) - n_val - 600]).to(device)
            va_rows = torch.from_numpy(rows[len(rows) - n_val:]).to(device)
            xseq = standardize(xseq_raw, tr_rows)
            xctx = standardize(xctx_raw, tr_rows)
            y_mean = torch.nanmean(y[tr_rows], dim=0)
            y_std = torch.nanmean((y[tr_rows] - y_mean) ** 2, dim=0).sqrt().clamp_min(1e-6)
            preds, infos = [], []
            for seed in range(a.seeds):
                model, info = train_one(xseq, xctx, y, y_mean, y_std, tr_rows, va_rows, a, 1000 + seed, device)
                preds.append(predict(model, xseq, xctx, torch.from_numpy(test_rows).to(device), y_mean, y_std, a, device))
                infos.append(info)
                del model
            pred = np.mean(preds, axis=0)
            np.save(pred_file, pred)
            d = {"window": tag, "train_rows": int(len(tr_rows)), "seconds": round(time.time() - t1),
                 "val_gain_pct": [round(i["val_gain_pct"], 3) for i in infos], "epochs": [i["epochs"] for i in infos]}
            diag.append(d)
            print(f"[wf] {tag}: {json.dumps(d)}", flush=True)
            torch.cuda.empty_cache()

        for sname, (cfg, barriers, _, thresholds) in sets.items():
            for b in barriers:
                sl_, ss_ = sims[(sname, b.name)]
                sc = {}
                for side in (1, -1):
                    full = np.full(n, -np.inf)
                    full[test_rows] = pred[:, targets.index((sname, b.name, side))]
                    sc[side] = full
                wt = trad[sname][ws_pos:we_pos + 1]
                window_rows[sname].append({
                    "barrier": b.name, "window": tag,
                    "gold_move_pct": float(df.close.iloc[we_pos] / df.close.iloc[ws_pos] - 1) * 100,
                    "base_mean_R_long": float(np.nanmean(sl_.R.to_numpy()[ws_pos:we_pos + 1][wt])),
                    "base_mean_R_short": float(np.nanmean(ss_.R.to_numpy()[ws_pos:we_pos + 1][wt])),
                    "train_rows": int(len(rows)),
                })
                for th in thresholds:
                    for mode in SIDE_MODES:
                        tr = xp.backtest(sc[1], sc[-1], sl_, ss_, trad[sname], ws_pos, we_pos, th, mode)
                        if len(tr):
                            wf_trades[sname].append(tr.assign(window=tag, barrier=b.name, threshold=th, side_mode=mode))

    for sname in sets:
        d = out_dir / sname
        d.mkdir(exist_ok=True)
        allt = pd.concat(wf_trades[sname], ignore_index=True) if wf_trades[sname] else pd.DataFrame()
        allt.to_csv(d / "wf_trades.csv.gz", index=False)
        pd.DataFrame(window_rows[sname]).to_csv(d / "wf_windows.csv", index=False)
        grid = []
        for (bn, th, mode), t in allt.groupby(["barrier", "threshold", "side_mode"]):
            st = xp.trade_stats(t)
            grid.append({"barrier": bn, "threshold": th, "side_mode": mode,
                         **{k: st[k] for k in ("trades", "mean_R", "total_R", "win_rate", "profit_factor", "max_dd_R", "sqn")}})
        pd.DataFrame(grid).sort_values("sqn", ascending=False).to_csv(d / "wf_grid.csv", index=False)
    (out_dir / "diagnostics.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
