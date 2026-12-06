"""Per-month best time shift (in 5m bars) between gold and aux returns - guards against look-ahead."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from xau_pipeline import load_csv  # noqa: E402

gold, aux = load_csv(sys.argv[1]), load_csv(sys.argv[2])
start = sys.argv[3] if len(sys.argv) > 3 else "2015-01-01"
rg = np.log(gold.close).diff()[gold.index >= start]
ra = np.log(aux.close).diff()
shifts = [-24, -12, -2, -1, 0, 1, 2, 12, 24]  # bars; +k = aux timestamp moved k bars later
rows = []
for per, g in rg.groupby(rg.index.to_period("M")):
    cs = []
    for k in shifts:
        a = ra.copy()
        a.index = a.index + pd.Timedelta(minutes=5 * k)
        j = g.index.intersection(a.index)
        cs.append(float(g.reindex(j).corr(a.reindex(j))) if len(j) > 500 else np.nan)
    if np.all(np.isnan(cs)):
        continue
    rows.append((str(per), shifts[int(np.nanargmax(cs))], round(float(np.nanmax(cs)), 3), round(cs[shifts.index(0)], 3)))
df = pd.DataFrame(rows, columns=["month", "best_shift_bars", "best_corr", "corr_at_0"])
print("months:", len(df), " months where best shift != 0:", int((df.best_shift_bars != 0).sum()))
print(df[df.best_shift_bars != 0].to_string(index=False))
print("lowest corr_at_0 months:\n" + df.nsmallest(5, "corr_at_0").to_string(index=False))
