"""Compare two MT exports on their overlapping range (data revisions between downloads)."""
import sys

import numpy as np
import pandas as pd


def load(p):
    d = pd.read_csv(p, header=None, names=["d", "t", "open", "high", "low", "close", "vol"])
    d.index = pd.to_datetime(d.d + " " + d.t, format="%Y.%m.%d %H:%M")
    return d[["open", "high", "low", "close", "vol"]]


a, b = load(sys.argv[1]), load(sys.argv[2])
a = a[(a.index >= "2019-01-01") & (a.index < "2026-08-01")]
b = b[(b.index >= "2019-01-01") & (b.index < "2026-08-01")]
common = a.index.intersection(b.index)
print("old bars", len(a), "new bars", len(b), "common", len(common))
print("only in old", len(a.index.difference(b.index)), "only in new", len(b.index.difference(a.index)))
for c in ["open", "high", "low", "close"]:
    diff = (a.loc[common, c] - b.loc[common, c]).abs()
    print(f"{c}: share differing {np.mean(diff > 1e-9):.4f}  mean |diff| {diff.mean():.4f}  max {diff.max():.2f}")
diff = (a.loc[common, "close"] - b.loc[common, "close"]).abs()
print("differing close by year:")
print((diff > 1e-9).groupby(common.year).mean().round(4).to_string())
