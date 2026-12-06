"""Apply the pre-registered criteria from runs/hypothesis_v3_wide.md to a walk-forward run."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d = Path(sys.argv[1])
grid = pd.read_csv(d / "wf_grid.csv")
trades = pd.read_csv(d / "wf_trades.csv.gz")
windows = pd.read_csv(d / "wf_windows.csv")
n_windows = windows.window.nunique()

rows = []
for (barrier, th, mode), t in trades.groupby(["barrier", "threshold", "side_mode"]):
    w = windows[windows.barrier == barrier].set_index("window")
    R = t.R.to_numpy()
    per_w = t.groupby("window").R.sum().reindex(w.index).fillna(0.0)
    base = np.where(t.side == 1, t.window.map(w.base_mean_R_long), t.window.map(w.base_mean_R_short))
    up = w.gold_move_pct > 0
    sqn = R.mean() / R.std(ddof=1) * math.sqrt(len(R)) if len(R) > 1 and R.std(ddof=1) > 0 else float("nan")
    rows.append({
        "barrier": barrier, "threshold": th, "side_mode": mode, "trades": len(R),
        "long_share": float((t.side == 1).mean()), "mean_R": R.mean(), "total_R": R.sum(), "sqn": sqn,
        "win_rate": float((R > 0).mean()),
        "frac_windows_pos": float((per_w > 0).mean()), "worst_window_R": float(per_w.min()),
        "random_mean_R": float(np.mean(base)), "excess_R": float(R.mean() - np.mean(base)),
        "R_gold_up": float(per_w[up].sum()), "R_gold_down": float(per_w[~up].sum()),
        # user's yardstick: USD per oz per month (6-month windows, last one is 3 months)
        "usd_month_all": float(t.pnl.sum() / (6 * n_windows - 3)),
        "usd_month_2025plus": float(t.pnl[t.window >= "2025-01-01"].sum() / 15),
    })
res = pd.DataFrame(rows)
res["c_trades"] = res.trades >= 300
res["c_sqn"] = (res.mean_R > 0) & (res.sqn >= 2.5)
res["c_windows"] = res.frac_windows_pos >= 0.6
res["c_excess"] = res.excess_R > 0
res["c_both_regimes"] = (res.R_gold_up > 0) & (res.R_gold_down > 0)
crit = ["c_trades", "c_sqn", "c_windows", "c_excess", "c_both_regimes"]
res["n_pass"] = res[crit].sum(axis=1)
res["PASS"] = res.n_pass == len(crit)
res = res.sort_values(["PASS", "sqn"], ascending=False)
res.to_csv(d / "v3_criteria.csv", index=False)

show = ["barrier", "threshold", "side_mode", "trades", "long_share", "mean_R", "total_R", "sqn", "win_rate",
        "frac_windows_pos", "worst_window_R", "excess_R", "R_gold_up", "R_gold_down",
        "usd_month_all", "usd_month_2025plus", "n_pass"]
pd.set_option("display.width", 250)
print(f"windows={n_windows}  gold-up windows={int((windows.drop_duplicates('window').gold_move_pct > 0).sum())}")
print(f"combinations with trades: {len(res)}   PASS all criteria: {int(res.PASS.sum())}")
print("criteria pass counts:", {c: int(res[c].sum()) for c in crit})
print("\nTop 15 by SQN:")
print(res.sort_values("sqn", ascending=False).head(15)[show].round(3).to_string(index=False))
print("\nBase (random entry) mean R per barrier, averaged over windows:")
print(windows.groupby("barrier")[["base_mean_R_long", "base_mean_R_short"]].mean().round(4).to_string())

for _, r in res[res.PASS].head(5).iterrows():
    t = trades[(trades.barrier == r.barrier) & np.isclose(trades.threshold, r.threshold) & (trades.side_mode == r.side_mode)]
    w = windows[windows.barrier == r.barrier].set_index("window")
    pw = t.groupby("window").agg(trades=("R", "size"), total_R=("R", "sum")).reindex(w.index).fillna(0)
    pw["gold_move_pct"] = w.gold_move_pct
    print(f"\nPASS: {r.barrier} th={r.threshold} {r.side_mode}\n{pw.round(2).to_string()}")
print("\nVERDICT:", "AT LEAST ONE CONFIG PASSES" if res.PASS.any() else "NO CONFIG PASSES")
