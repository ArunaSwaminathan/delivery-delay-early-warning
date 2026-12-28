"""Generate synthetic order line items with time spent in each fulfillment stage.

Stages run in order: verification, fill, quality check, ship, delivery. Stage times
depend on things known when a line item enters a stage (warehouse, product type, the
queue at that moment, weekday and hour, cold-chain handling, whether an approval is
needed), plus noise with a long right tail. No real data is used.

Usage: python scripts/generate_synthetic_orders.py [--days 180] [--per-day 900] [--seed 5]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "line_items.parquet"

WAREHOUSES = {"North": 1.0, "South": 1.15, "West": 0.9}
PRODUCT_TYPES = {"Standard": 1.0, "Compounded": 1.8, "Controlled": 1.4, "Refrigerated": 1.3}
STAGES = ["verify", "fill", "qc", "ship", "deliver"]
# Typical hours per stage before multipliers
BASE_HOURS = {"verify": 3.0, "fill": 6.0, "qc": 1.5, "ship": 4.0, "deliver": 40.0}


def generate(days: int, per_day: int, seed: int, end: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp(end)
    start_ts = end_ts - pd.Timedelta(days=days)
    n = int(days * per_day)
    entered = start_ts + pd.to_timedelta(rng.uniform(0, days * 24, n), unit="h")
    entered = entered.sort_values()
    wh = rng.choice(list(WAREHOUSES), n, p=[0.45, 0.35, 0.20])
    pt = rng.choice(list(PRODUCT_TYPES), n, p=[0.6, 0.15, 0.1, 0.15])
    needs_approval = rng.random(n) < np.where(pt == "Controlled", 0.5, 0.12)
    cold_chain = pt == "Refrigerated"
    expedited = rng.random(n) < 0.08

    df = pd.DataFrame(
        {
            "line_item_id": [f"L{i:07d}" for i in range(n)],
            "entered_at": entered,
            "warehouse": wh,
            "product_type": pt,
            "needs_approval": needs_approval,
            "cold_chain": cold_chain,
            "expedited": expedited,
        }
    )
    # Queue at entry: items that entered the same warehouse in the previous 24 hours, a proxy for backlog
    df["queue_24h"] = 0
    for w in WAREHOUSES:
        m = df.warehouse == w
        s = pd.Series(1, index=df.loc[m, "entered_at"])
        df.loc[m, "queue_24h"] = s.rolling("24h").sum().to_numpy() - 1

    # A staffing shortfall at South in the last month slows fill and QC
    shortfall = (df.warehouse == "South") & (df.entered_at > end_ts - pd.Timedelta(days=30))

    t = df.entered_at.copy()
    for stage in STAGES:
        hour = t.dt.hour.to_numpy()
        dow = t.dt.dayofweek.to_numpy()
        mult = (
            df.warehouse.map(WAREHOUSES).to_numpy()
            * df.product_type.map(PRODUCT_TYPES).to_numpy()
            * (1 + 0.0009 * np.clip(df.queue_24h.to_numpy() - 600, 0, None))
            * np.where(dow >= 5, 1.6 if stage != "deliver" else 1.2, 1.0)
            * np.where((hour >= 17) | (hour < 7), 1.5 if stage in ("verify", "fill", "qc") else 1.0, 1.0)
            * np.where(df.expedited, 0.6, 1.0)
        )
        if stage == "verify":
            mult = mult * np.where(df.needs_approval, 3.0, 1.0)
        if stage in ("fill", "qc"):
            mult = mult * np.where(shortfall, 1.7, 1.0)
        if stage == "ship":
            mult = mult * np.where(df.cold_chain & (dow == 4), 2.5, 1.0)  # cold-chain waits over the weekend
        hours = BASE_HOURS[stage] * mult * rng.lognormal(0, 0.35, n)
        df[f"{stage}_entered_at"] = t
        df[f"{stage}_hours"] = hours.round(2)
        t = t + pd.to_timedelta(hours, unit="h")
    df["delivered_at"] = t
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--per-day", type=int, default=900)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--end", default="2026-11-30")
    args = parser.parse_args()
    df = generate(args.days, args.per_day, args.seed, args.end)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Wrote {len(df):,} line items to {OUT}")


if __name__ == "__main__":
    main()
