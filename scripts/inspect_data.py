"""Quick data audit of the MT4/MT5 history export (date,time,o,h,l,c,vol)."""
import sys

import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1], header=None, names=["d", "t", "open", "high", "low", "close", "vol"])
df.index = pd.to_datetime(df.d + " " + df.t, format="%Y.%m.%d %H:%M")
df = df.drop(columns=["d", "t"])
print(len(df), df.index.min(), df.index.max())
print("dups", df.index.duplicated().sum(), "monotonic", df.index.is_monotonic_increasing)
bad = (df.high < df[["open", "close", "low"]].max(axis=1)) | (df.low > df[["open", "close", "high"]].min(axis=1))
print("bad ohlc", bad.sum())
print(df.groupby(df.index.year).size().to_string())

d = df[df.index >= "2019-01-01"]
gaps = d.index.to_series().diff()
g = gaps[gaps > pd.Timedelta("2h")]
print("gaps>2h since 2019:", len(g))
print(g.sort_values().tail(15).to_string())
print(d.groupby(d.index.to_period("M")).size().tail(16).to_string())
print(d.tail(3))

r = np.log(d.close).diff()
print("std 5m ret by year")
print(r.groupby(d.index.year).std().to_string())
print("median H-L $ by year")
print((d.high - d.low).groupby(d.index.year).median().to_string())
print("bars per hour (server time)")
print(d.groupby(d.index.hour).size().to_string())
print("flat bars frac", (d.high == d.low).mean())
print("price decimals sample", d.close.tail(20).tolist())
