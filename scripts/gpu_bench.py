"""Speed of one walk-forward-sized training: LightGBM on CPU vs XGBoost on the GPU (pipeline settings)."""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from xau_pipeline import Config, fit_regressor  # noqa: E402

n, f = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000, 85
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 16
rng = np.random.default_rng(0)
X = rng.normal(size=(n, f)).astype(np.float32)
y = (0.05 * X[:, 0] - 0.03 * X[:, 1] * X[:, 2] + rng.normal(size=n)).astype(np.float32)
for lib in ("lgb", "xgb_gpu", "xgb_gpu"):  # second GPU pass = without CUDA start-up cost
    cfg = Config(model_lib=lib)
    cfg.lgb_params["num_threads"] = threads
    t0 = time.time()
    model, _ = fit_regressor(X, y, cfg, rounds=300)
    pred = model.predict(X[:200_000])
    print(f"{lib}: {time.time() - t0:.1f}s for 300 rounds + predict on {n:,} x {f}  corr(pred, y)={np.corrcoef(pred, y[:200_000])[0, 1]:.3f}")
