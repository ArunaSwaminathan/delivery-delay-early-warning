"""Train, evaluate and apply one P90 quantile model per fulfillment stage.

Usage:
    python -m early_warning.model train   [--as-of 2026-11-30]
    python -m early_warning.model score   [--as-of 2026-11-30]
"""

from __future__ import annotations

import argparse
import json
import pickle

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from early_warning import config


def stage_frame(df: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Features as of the moment each line item entered ``stage``, plus the hours it took."""
    t = pd.to_datetime(df[f"{stage}_entered_at"])
    out = pd.DataFrame(
        {
            "line_item_id": df.line_item_id,
            "entered_at": t,
            "warehouse": df.warehouse.astype("category"),
            "product_type": df.product_type.astype("category"),
            "queue_24h": df.queue_24h.astype(float),
            "hour": t.dt.hour,
            "dow": t.dt.dayofweek,
            "is_weekend": (t.dt.dayofweek >= 5).astype(int),
            "after_hours": ((t.dt.hour >= 17) | (t.dt.hour < 7)).astype(int),
            "needs_approval": df.needs_approval.astype(int),
            "cold_chain": df.cold_chain.astype(int),
            "expedited": df.expedited.astype(int),
        }
    )
    if f"{stage}_hours" in df:
        out["hours"] = df[f"{stage}_hours"].astype(float)
    return out


def features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[config.CATEGORICAL + config.NUMERIC]


def fit(frame: pd.DataFrame) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(objective="quantile", alpha=config.QUANTILE, **config.LGBM_PARAMS).fit(
        features(frame), frame.hours, categorical_feature=config.CATEGORICAL
    )


def evaluate(model, test: pd.DataFrame, stage: str) -> dict:
    """Coverage of the P90, and how well the alert finds line items that actually ran late."""
    p90 = model.predict(features(test))
    tol = config.TOLERANCE_HOURS[stage]
    late = test.hours > tol
    alert = p90 > tol
    tp = int((late & alert).sum())
    return {
        "stage": stage,
        "test_rows": int(len(test)),
        "p90_coverage": float((test.hours <= p90).mean()),  # target about 0.90
        "late_rate": float(late.mean()),
        "alert_rate": float(alert.mean()),
        "alert_precision": float(tp / alert.sum()) if alert.sum() else None,
        "alert_recall": float(tp / late.sum()) if late.sum() else None,
    }


def train(as_of: str) -> pd.DataFrame:
    df = pd.read_parquet(config.SOURCE_PATH)
    cut = pd.Timestamp(as_of)
    rows = []
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for stage in config.STAGES:
        f = stage_frame(df, stage)
        # Only items that finished the stage before the as-of date are usable for training
        done = f[(f.entered_at + pd.to_timedelta(f.hours, unit="h")) < cut]
        test_start = cut - pd.Timedelta(days=config.TEST_DAYS)
        train_df = done[(done.entered_at >= test_start - pd.Timedelta(days=config.TRAIN_DAYS)) & (done.entered_at < test_start)]
        test_df = done[done.entered_at >= test_start]
        m = fit(train_df)
        metrics = evaluate(m, test_df, stage)
        metrics["as_of"] = as_of
        rows.append(metrics)
        # Refit on all recent history for scoring
        final = fit(done[done.entered_at >= cut - pd.Timedelta(days=config.TRAIN_DAYS + config.TEST_DAYS)])
        with open(config.MODEL_DIR / f"{stage}.pkl", "wb") as fh:
            pickle.dump(final, fh)
    metrics = pd.DataFrame(rows)
    metrics["coverage_ok"] = metrics.p90_coverage >= config.MIN_P90_COVERAGE
    (config.MODEL_DIR / "metrics.json").write_text(metrics.to_json(orient="records", indent=2))
    con = duckdb.connect(config.WAREHOUSE_PATH.as_posix())
    con.register("_m", metrics)
    con.execute(f"CREATE TABLE IF NOT EXISTS {config.METRICS_TABLE} AS SELECT * FROM _m WHERE FALSE")
    con.execute(f"INSERT INTO {config.METRICS_TABLE} SELECT * FROM _m")
    con.close()
    metrics["coverage_ok"] = metrics.p90_coverage >= config.MIN_P90_COVERAGE
    cols = ["stage", "p90_coverage", "late_rate", "alert_rate", "alert_precision", "alert_recall", "coverage_ok"]
    print(metrics[cols].round(3).to_string(index=False))
    for stage in metrics.loc[~metrics.coverage_ok, "stage"]:
        print(f"  DRIFT: {stage} P90 covers only {metrics.set_index('stage').p90_coverage[stage]:.0%} of recent items; check what changed")
    return metrics


def score(as_of: str) -> pd.DataFrame:
    """Score line items currently in each stage (entered before as-of, not yet finished)."""
    df = pd.read_parquet(config.SOURCE_PATH)
    cut = pd.Timestamp(as_of)
    out = []
    for stage in config.STAGES:
        with open(config.MODEL_DIR / f"{stage}.pkl", "rb") as fh:
            model = pickle.load(fh)
        f = stage_frame(df, stage)
        finished = f.entered_at + pd.to_timedelta(f.hours, unit="h")
        open_now = f[(f.entered_at <= cut) & (finished > cut)].copy()  # in this stage right now
        if open_now.empty:
            continue
        open_now["p90_hours"] = model.predict(features(open_now)).round(2)
        open_now["hours_so_far"] = ((cut - open_now.entered_at).dt.total_seconds() / 3600).round(2)
        tol = config.TOLERANCE_HOURS[stage]
        open_now["tolerance_hours"] = tol
        open_now["alert"] = (open_now.p90_hours > tol) | (open_now.hours_so_far > tol)
        open_now["alert_reason"] = np.select(
            [open_now.hours_so_far > tol, open_now.p90_hours > tol],
            ["already over tolerance", "predicted P90 over tolerance"],
            default=None,
        )
        open_now["stage"] = stage
        out.append(open_now)
    scored = pd.concat(out)
    scored["scored_at"] = cut
    cols = ["scored_at", "line_item_id", "stage", "warehouse", "product_type", "entered_at", "hours_so_far", "p90_hours", "tolerance_hours", "alert", "alert_reason"]
    scored = scored[cols]
    scored["warehouse"] = scored.warehouse.astype(str)
    scored["product_type"] = scored.product_type.astype(str)

    con = duckdb.connect(config.WAREHOUSE_PATH.as_posix())
    con.register("_s", scored)
    con.execute(f"CREATE TABLE IF NOT EXISTS {config.ALERTS_TABLE} AS SELECT * FROM _s WHERE FALSE")
    con.execute(f"DELETE FROM {config.ALERTS_TABLE} WHERE scored_at = ?", [cut])
    con.execute(f"INSERT INTO {config.ALERTS_TABLE} SELECT * FROM _s")
    summary = con.execute(
        f"""
        SELECT stage, warehouse, COUNT(*) AS in_stage, SUM(alert::INT) AS alerts,
               ROUND(AVG(alert::INT), 3) AS alert_rate
        FROM {config.ALERTS_TABLE} WHERE scored_at = ?
        GROUP BY ALL ORDER BY alert_rate DESC LIMIT 10
        """,
        [cut],
    ).fetchdf()
    con.close()
    print(f"Scored {len(scored):,} open line items as of {as_of}; {int(scored.alert.sum()):,} alerts")
    print(summary.to_string(index=False))
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["train", "score"])
    parser.add_argument("--as-of", default="2026-11-30")
    args = parser.parse_args()
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (train if args.job == "train" else score)(args.as_of)


if __name__ == "__main__":
    main()
