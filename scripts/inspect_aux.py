"""Coverage of an auxiliary symbol export and its alignment with the gold bars."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from xau_pipeline import load_csv  # noqa: E402

gold, aux = load_csv(sys.argv[1]), load_csv(sys.argv[2])
print("aux:", len(aux), aux.index[0], "..", aux.index[-1])
print(aux.tail(3).to_string())
print("aux bars per year:\n" + aux.groupby(aux.index.year).size().to_string())
g = gold[gold.index >= "2009-01-01"]
a = aux[aux.index >= "2009-01-01"]
common = g.index.intersection(a.index)
print(f"gold bars since 2009: {len(g):,}  with an aux bar at the same timestamp: {len(common):,} ({len(common) / len(g):.2%})")
miss = pd.Series(~g.index.isin(a.index), index=g.index)
print("share of gold bars without aux bar, by year:\n" + miss.groupby(g.index.year).mean().round(4).to_string())
print("... by server hour:\n" + miss.groupby(g.index.hour).mean().round(3).to_string())
rg = np.log(g.close).diff().reindex(common)
ra = np.log(a.close).diff().reindex(common)
print("5m return correlation gold vs aux by year:\n" + rg.groupby(common.year).corr(ra).round(3).to_string())
