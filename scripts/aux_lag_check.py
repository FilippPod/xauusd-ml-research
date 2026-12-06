"""Find holes in the aux export and the time offset between gold and aux history per year."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from xau_pipeline import load_csv  # noqa: E402

gold, aux = load_csv(sys.argv[1]), load_csv(sys.argv[2])

gaps = aux.index.to_series().diff()
big = gaps[gaps > pd.Timedelta(days=4)]
print("aux holes > 4 days:")
for ts, g in big.items():
    print("  ", aux.index[aux.index.get_loc(ts) - 1], "->", ts, g)
m = aux[aux.index >= "2025-10-01"].groupby(aux[aux.index >= "2025-10-01"].index.to_period("M")).size()
print("aux bars per month since 2025-10:\n" + m.to_string())

rg = np.log(gold.close).diff()
ra = np.log(aux.close).diff()
print("\ncorrelation of 5m returns at aux shifted by k hours (best k per year):")
for year in range(2011, 2027):
    g = rg[rg.index.year == year]
    best = []
    for k in range(-4, 5):
        a = ra.copy()
        a.index = a.index + pd.Timedelta(hours=k)
        j = g.index.intersection(a.index)
        best.append((round(float(g.reindex(j).corr(a.reindex(j))), 3), k))
    print(year, "best (corr, shift_h):", max(best), " at 0h:", [b for b in best if b[1] == 0][0][0])
print("\ngold bars per server hour, 2012 vs 2018 (shows session break position):")
for y in (2012, 2014, 2015, 2018):
    gy = gold[gold.index.year == y]
    print(y, gy.groupby(gy.index.hour).size().to_dict())
