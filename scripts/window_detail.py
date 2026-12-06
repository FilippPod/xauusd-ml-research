"""Per-window breakdown of one walk-forward configuration: window_detail.py RUN_DIR barrier threshold mode"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d, barrier, th, mode = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), sys.argv[4]
t = pd.read_csv(d / "wf_trades.csv.gz")
w = pd.read_csv(d / "wf_windows.csv")
t = t[(t.barrier == barrier) & np.isclose(t.threshold, th) & (t.side_mode == mode)]
w = w[w.barrier == barrier].set_index("window")
pw = t.groupby("window").agg(trades=("R", "size"), total_R=("R", "sum"), usd=("pnl", "sum")).reindex(w.index).fillna(0)
pw["gold_move_pct"] = w.gold_move_pct
active = pw[pw.trades > 0]
print(pw.round(1).to_string())
print(f"\nactive windows {len(active)}/{len(pw)}, positive among active {int((active.total_R > 0).sum())} "
      f"({(active.total_R > 0).mean():.0%}), trades in top-3 windows {active.trades.nlargest(3).sum() / pw.trades.sum():.0%}, "
      f"R in top-3 windows {active.total_R.nlargest(3).sum():.1f} of {pw.total_R.sum():.1f}")
