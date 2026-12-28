"""Checks that features use only what's known at stage entry, and that the P90 model is calibrated."""

import numpy as np
import pandas as pd

from early_warning import config
from early_warning.model import evaluate, fit, stage_frame


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, 24 * 60, n), unit="h")
    df = pd.DataFrame(
        {
            "line_item_id": [f"L{i}" for i in range(n)],
            "warehouse": rng.choice(["A", "B"], n),
            "product_type": rng.choice(["X", "Y"], n),
            "needs_approval": rng.random(n) < 0.2,
            "cold_chain": False,
            "expedited": False,
            "queue_24h": rng.integers(100, 900, n),
            "verify_entered_at": t,
        }
    )
    df["verify_hours"] = (3 * np.where(df.needs_approval, 3, 1) * rng.lognormal(0, 0.3, n)).round(2)
    return df


def test_stage_frame_uses_entry_time_only():
    df = _toy(10)
    f = stage_frame(df, "verify")
    assert set(config.CATEGORICAL + config.NUMERIC) <= set(f.columns)
    assert (f.hour == df.verify_entered_at.dt.hour).all()
    assert "delivered_at" not in f.columns


def test_p90_coverage_is_close_to_target():
    df = _toy()
    f = stage_frame(df, "verify")
    train, test = f.iloc[:3000], f.iloc[3000:]
    m = fit(train)
    metrics = evaluate(m, test, "verify")
    assert 0.84 <= metrics["p90_coverage"] <= 0.96
