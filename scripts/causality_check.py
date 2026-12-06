"""Look-ahead test: a feature row at bar t must not change when later bars are appended."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from xau_pipeline import Config, build_features, load_csv  # noqa: E402

gold = load_csv(sys.argv[1])
aux = load_csv(sys.argv[2]) if len(sys.argv) > 2 else None
gold = gold[(gold.index >= "2024-06-01") & (gold.index < "2026-04-01")]
if aux is not None:
    aux = aux[(aux.index >= "2024-06-01") & (aux.index < "2026-04-01")]
cfg = Config(htf_features=True, barrier_atr="slow")
full, atr_full = build_features(gold, cfg, aux)
rng = np.random.default_rng(0)
worst = 0.0
bad = set()
for cut in rng.integers(len(gold) // 2, len(gold) - 2000, 12):
    ts = gold.index[cut]
    part, atr_part = build_features(gold.iloc[: cut + 1], cfg, None if aux is None else aux[aux.index <= ts])
    a, b = full.iloc[cut].to_numpy(np.float64), part.iloc[-1].to_numpy(np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b) / (1e-6 + np.abs(a)))
    diff = np.where(np.isnan(diff), np.inf, diff)
    for name, dv in zip(full.columns, diff):
        if dv > 1e-4:
            bad.add(name)
    worst = max(worst, float(diff.max()), abs(float(atr_full.iloc[cut] - atr_part.iloc[-1])))
print(f"features={full.shape[1]} cut points=12 worst relative difference={worst:.2e}")
print("LOOK-AHEAD in:", sorted(bad) if bad else "none - all features depend only on bars <= t")
