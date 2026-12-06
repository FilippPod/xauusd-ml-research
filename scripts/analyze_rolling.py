"""Evaluate the pre-registered criteria from runs/hypothesis_rolling.md."""
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

roll_dir, exp_dir = Path(sys.argv[1]), Path(sys.argv[2])


def load(d):
    g = pd.read_csv(d / "wf_grid.csv")
    t = pd.read_csv(d / "wf_trades.csv.gz")
    w = pd.read_csv(d / "wf_windows.csv")
    return g, t, w


def per_window(trades, windows, barrier, th, mode):
    t = trades[(trades.barrier == barrier) & np.isclose(trades.threshold, th) & (trades.side_mode == mode)]
    w = windows[windows.barrier == barrier].set_index("window")
    agg = t.groupby("window").agg(trades=("R", "size"), total_R=("R", "sum"), mean_R=("R", "mean"))
    out = w[["gold_move_pct", "base_mean_R_long", "base_mean_R_short"]].join(agg).fillna({"trades": 0, "total_R": 0.0})
    return t, out


def h1(name, trades, windows):
    t, pw = per_window(trades, windows, "sl1.5_tp1.5_h24", 0.0, "short")
    R = t.R.to_numpy()
    sqn = R.mean() / R.std(ddof=1) * math.sqrt(len(R)) if len(R) > 1 else float("nan")
    active = pw[pw.trades > 0]
    up = pw[pw.gold_move_pct > 0]
    # random short baseline: trade-weighted average of the window's unconditional short mean R
    base = float((active.base_mean_R_short * active.trades).sum() / active.trades.sum()) if len(active) else float("nan")
    c = {
        "1_total_R>0_and_SQN>=2": bool(R.sum() > 0 and sqn >= 2.0),
        "2_>=55%_active_windows_positive": bool(len(active) and (active.total_R > 0).mean() >= 0.55),
        "3_sum_R_in_up_windows>=0": bool(up.total_R.sum() >= 0),
        "4_mean_R>random_short": bool(len(R) and R.mean() > base),
    }
    print(f"\n===== H1 [{name}] sl1.5_tp1.5_h24 / short / th 0.0 =====")
    print(f"trades={len(R)} total_R={R.sum():.1f} mean_R={R.mean() if len(R) else float('nan'):.4f} SQN={sqn:.2f} "
          f"win_rate={(R > 0).mean() if len(R) else float('nan'):.3f}")
    print(f"active windows={len(active)}/{len(pw)}  positive={int((active.total_R > 0).sum())}  "
          f"R in gold-UP windows={up.total_R.sum():.1f} ({len(up)} windows)  R in gold-DOWN windows="
          f"{pw[pw.gold_move_pct <= 0].total_R.sum():.1f}  random-short mean R={base:.4f}")
    print(pw.round(3).to_string())
    print("criteria:", json.dumps(c, indent=1), "\nH1 PASS" if all(c.values()) else "\nH1 FAIL")
    return c, pw


gr, tr, wr = load(roll_dir)
ge, te, we = load(exp_dir)
c_roll, pw_roll = h1("ROLL3", tr, wr)
c_exp, pw_exp = h1("EXP", te, we)

# ---------------- H2 ----------------
key = ["barrier", "threshold", "side_mode"]
m = gr[key + ["total_R", "trades", "sqn"]].merge(ge[key + ["total_R", "trades", "sqn"]], on=key, suffixes=("_roll", "_exp"))
both_trade = m[(m.trades_roll > 0) | (m.trades_exp > 0)]
win_share = float((both_trade.total_R_roll > both_trade.total_R_exp).mean())


def robust(g):
    ok = g[(g.trades >= 150) & (g.mean_R > 0) & (g.frac_windows_positive >= 0.6)]
    return ok.sort_values("sqn", ascending=False)


print("\n===== H2 rolling-3y vs expanding =====")
print(f"combinations where at least one variant trades: {len(both_trade)} / {len(m)}")
print(f"ROLL3 higher total R in {win_share:.1%} of them")
for name, g in (("ROLL3", gr), ("EXP", ge)):
    rb = robust(g)
    print(f"\n[{name}] robust configs: {len(rb)}")
    cols = ["barrier", "threshold", "side_mode", "trades", "mean_R", "total_R", "win_rate", "profit_factor",
            "max_dd_R", "sqn", "frac_windows_positive", "worst_window_R"]
    print((rb if len(rb) else g.sort_values("sqn", ascending=False)).head(8)[cols].round(3).to_string(index=False))
h2_pass = win_share > 0.6 and len(robust(gr)) > 0
print("\nH2 PASS" if h2_pass else "\nH2 FAIL")

# By-mode summary for ROLL3 vs EXP (does the edge depend on direction?)
for name, t in (("ROLL3", tr), ("EXP", te)):
    s = t[np.isclose(t.threshold, 0.0) & (t.barrier == "sl1.5_tp1.5_h24")].groupby("side_mode").R.agg(["size", "sum", "mean"])
    print(f"\n[{name}] sl1.5_tp1.5_h24 th=0.0 by mode:\n{s.round(4).to_string()}")
