"""Reproduce the original Quantformer backtest.

  run_legacy.py demo OUT                      -> original --demo (synthetic data, all folds)
  run_legacy.py csv OUT CSV [--allow-session-gap]
                                              -> real MT export, monthly test folds Apr-Jul 2026
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantformer_original as q  # noqa: E402

mode, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

if mode == "demo":
    cfg = q.demo_config()
    raw = q.generate_synthetic_ohlc(cfg, days=20)
else:
    cfg = q.Config()
    if "--allow-session-gap" in sys.argv:
        q.MAX_CONTIGUOUS_GAP_MIN = 90
    raw = pd.read_csv(sys.argv[3], header=None, names=["d", "t", "open", "high", "low", "close", "vol"])
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.d + " " + raw.t, format="%Y.%m.%d %H:%M"), name="timestamp")
    raw = raw[["open", "high", "low", "close"]]
    # Start chosen so that fold 0 test == 2026-04-01..2026-04-30 (180d train + 30d val before it).
    raw = raw[(raw.index >= "2025-09-03") & (raw.index < "2026-08-01")]

q.seed_everything(cfg.seed)
base = q.prepare_base_frame(raw, cfg)
folds = q.build_folds(base.index, cfg)
summary = []
for f in folds:
    print(f"=== fold {f.fold_id} test {f.test_start} .. {f.test_end}", flush=True)
    try:
        m, trades, inf, work = q.run_fold(base, f, cfg, out)
    except Exception as e:  # noqa: BLE001
        print("FOLD FAILED:", repr(e), flush=True)
        summary.append({"fold": f.fold_id, "error": repr(e)})
        continue
    trades.to_csv(out / f"trades_fold{f.fold_id}.csv", index=False)
    inf.to_csv(out / f"inference_fold{f.fold_id}.csv", index=False)
    print(json.dumps(m, indent=1, default=str), flush=True)
    if len(inf):
        print("p_upper q50/90/99/max", inf.p_upper.quantile([0.5, 0.9, 0.99, 1]).round(3).tolist())
        print("p_lower q50/90/99/max", inf.p_lower.quantile([0.5, 0.9, 0.99, 1]).round(3).tolist())
        print("ratio mfe/mae q01/50/99", (inf.pred_mfe / inf.pred_mae).quantile([0.01, 0.5, 0.99]).round(3).tolist())
    bt = m["backtest"]
    summary.append({"fold": f.fold_id, "test_start": str(f.test_start), "inference_rows": len(inf),
                    **{k: bt.get(k) for k in ["trades", "wins", "losses", "win_rate", "profit_factor",
                                              "total_usd_per_oz", "max_dd_usd_per_oz", "warning"]}})
print(pd.DataFrame(summary).to_string())
