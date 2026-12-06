"""How big is a 200 USD/oz/month target relative to what gold actually moves?"""
import sys

import pandas as pd

sys.path.insert(0, ".")
from xau_pipeline import load_csv  # noqa: E402

df = load_csv(sys.argv[1])
df = df[df.index >= "2019-01-01"]
day = df.groupby(df.index.normalize()).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"))
day["abs_move"] = (day.c - day.o).abs()
day["range"] = day.h - day.l
m = day.groupby(day.index.to_period("M")).agg(days=("c", "size"), sum_abs_move=("abs_move", "sum"),
                                               sum_range=("range", "sum"), first=("o", "first"), last=("c", "last"))
m["net_move"] = m["last"] - m["first"]
y = m.groupby(m.index.year)[["sum_abs_move", "sum_range"]].mean().round(0)
y["price"] = day.c.groupby(day.index.year).mean().round(0)
y["target_200_as_pct_of_abs_moves"] = (200 / y.sum_abs_move * 100).round(0)
print("Average per month, USD/oz:")
print(y.to_string())
print("\n2026 by month:")
print(m[m.index.year == 2026][["sum_abs_move", "sum_range", "net_move"]].round(0).to_string())
