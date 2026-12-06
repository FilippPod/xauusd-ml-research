"""A/B evaluation for runs/hypothesis_v4_eurusd.md: analyze_v4.py DIR_A DIR_B [min_trades]"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

dir_a, dir_b = Path(sys.argv[1]), Path(sys.argv[2])
min_trades = int(sys.argv[3]) if len(sys.argv) > 3 else 200
KEY = ["barrier", "threshold", "side_mode"]


def table(d: Path) -> pd.DataFrame:
    trades = pd.read_csv(d / "wf_trades.csv.gz")
    windows = pd.read_csv(d / "wf_windows.csv")
    n_windows = windows.window.nunique()
    rows = []
    for (barrier, th, mode), t in trades.groupby(KEY):
        w = windows[windows.barrier == barrier].set_index("window")
        R = t.R.to_numpy()
        per_w = t.groupby("window").R.sum().reindex(w.index).fillna(0.0)
        base = np.where(t.side == 1, t.window.map(w.base_mean_R_long), t.window.map(w.base_mean_R_short))
        up = w.gold_move_pct > 0
        sd = R.std(ddof=1) if len(R) > 1 else float("nan")
        rows.append({
            "barrier": barrier, "threshold": th, "side_mode": mode, "trades": len(R),
            "mean_R": R.mean(), "total_R": R.sum(),
            "sqn": R.mean() / sd * math.sqrt(len(R)) if sd and sd > 0 else float("nan"),
            "win_rate": float((R > 0).mean()), "frac_windows_pos": float((per_w > 0).mean()),
            "excess_R": float(R.mean() - np.mean(base)), "excess_sum": float((R - base).sum()),
            "R_gold_up": float(per_w[up].sum()), "R_gold_down": float(per_w[~up].sum()),
            "usd_month_all": float(t.pnl.sum() / (6 * n_windows - 3)),
            "usd_month_2025plus": float(t.pnl[t.window >= "2025-01-01"].sum() / 15),
        })
    res = pd.DataFrame(rows)
    res["PASS"] = ((res.trades >= min_trades) & (res.mean_R > 0) & (res.sqn >= 2.5) & (res.frac_windows_pos >= 0.6)
                   & (res.excess_R > 0) & (res.R_gold_up > 0) & (res.R_gold_down > 0))
    return res


a, b = table(dir_a), table(dir_b)
b.to_csv(dir_b / "v4_criteria.csv", index=False)
a.to_csv(dir_a / "v4_criteria.csv", index=False)
m = a.merge(b, on=KEY, how="outer", suffixes=("_A", "_B")).fillna({"total_R_A": 0.0, "total_R_B": 0.0, "trades_A": 0, "trades_B": 0})
share = float((m.total_R_B > m.total_R_A).mean())
ex_a = a.excess_sum.sum() / a.trades.sum()
ex_b = b.excess_sum.sum() / b.trades.sum()
pd.set_option("display.width", 250)
show = ["barrier", "threshold", "side_mode", "trades", "mean_R", "total_R", "sqn", "win_rate", "frac_windows_pos",
        "excess_R", "R_gold_up", "R_gold_down", "usd_month_all", "usd_month_2025plus", "PASS"]
print(f"===== {dir_a.name} (A, bez EURUSD)  vs  {dir_b.name} (B, z EURUSD) =====")
print(f"combinations: {len(m)}   B has higher total R in {share:.1%}")
print(f"trade-weighted excess over random: A={ex_a:+.4f} R  B={ex_b:+.4f} R")
print(f"sum of total_R over all combinations: A={a.total_R.sum():.0f}  B={b.total_R.sum():.0f}")
h_ab = share > 0.6 and ex_b > ex_a
print("H_A/B:", "PASS" if h_ab else "FAIL")
print(f"\nconfigs passing all trading criteria: A={int(a.PASS.sum())}  B={int(b.PASS.sum())}")
print("H_handel:", "PASS" if b.PASS.any() else "FAIL")
for name, t in (("A", a), ("B", b)):
    print(f"\nTop 8 by SQN [{name}]:")
    print(t.sort_values("sqn", ascending=False).head(8)[show].round(3).to_string(index=False))
