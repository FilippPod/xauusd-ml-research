"""Gap structure of the recent data: why seq_len=256 windows of the old pipeline are never complete."""
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1], header=None, names=list("dtohlcv"))
idx = pd.Series(pd.to_datetime(df.d + " " + df.t, format="%Y.%m.%d %H:%M"))
idx = idx[(idx >= "2025-09-01") & (idx < "2026-08-01")].reset_index(drop=True)
g = idx.diff().dt.total_seconds().div(60)
print("gap minutes value counts:\n" + g.value_counts().head(12).to_string())
r90 = (g > 90).cumsum().value_counts()
print("runs with gaps<=90min allowed: n", len(r90), "median len", r90.median(), "max", r90.max())
r5 = (g != 5).cumsum().value_counts()
print("strict 5m runs: n", len(r5), "median len", r5.median(), "max", r5.max(), "runs>=600 bars", int((r5 >= 600).sum()))
