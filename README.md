# Delivery-delay early warning

Predicts how long each order line item will spend in every fulfillment stage (verification, fill, quality check, ship, delivery) as a **90th-percentile estimate**. It alerts operations leaders **before** a line item breaks the service promise for that stage, rather than after the customer calls.

The whole project runs locally on synthetic data: one command generates the data, one command trains and one command scores.

## The decision it supports

> At the start of each shift, the warehouse lead sees which open line items are likely to blow through a stage's tolerance. They pull those items forward, add hands to the stage that's backing up, or warn customer care before the calls start.

The alert is tuned to the cost of being wrong. A missed late item means an unhappy customer and a care call, while a false alert costs a minute of a lead's attention. So the model predicts a **P90**, the time the item will finish within on 9 days out of 10, and alerts when that exceeds the tolerance.

## How it works

| Step | What it does |
| --- | --- |
| **One model per stage** | Each stage gets a LightGBM quantile regression (α = 0.90) on the hours a line item spends in that stage. |
| **Features known at stage entry** | Warehouse, product type, the queue over the last 24 hours, weekday and hour, after-hours entry, approval needed, cold chain and expedited. Nothing from later in the item's journey is used. |
| **Tolerance per stage** | The service promise for each step is set in `config.TOLERANCE_HOURS` (for example, quality check within 6 hours). |
| **Alerts** | An open line item is flagged when its predicted P90 is over the tolerance, or when it has already been in the stage longer than the tolerance. |
| **Honest evaluation** | Each model trains on 120 days and is tested on the next 28. The test reports P90 coverage (target ≈ 90%), the share of items that ran late, and the alert's precision and recall. |
| **Drift check** | If a stage's P90 covers less than 85% of recent items, the run prints a drift warning so someone investigates before trusting the alerts. |

## Run it

```bash
pip install -e ".[dev]"                     # or: uv sync --extra dev

python scripts/generate_synthetic_orders.py              # ~160,000 line items over 180 days
pytest
python -m early_warning.model train --as-of 2026-11-30   # fit, test and save one model per stage
python -m early_warning.model score --as-of 2026-11-30T09:00:00   # flag open line items
```

Example training output:

```
  stage  p90_coverage  late_rate  alert_rate  alert_precision  alert_recall  coverage_ok
 verify         0.899      0.067       0.141            0.446         0.935         True
   fill         0.735      0.123       0.135            0.499         0.548        False
     qc         0.721      0.133       0.141            0.504         0.534        False
   ship         0.898      0.053       0.130            0.299         0.738         True
deliver         0.902      0.055       0.190            0.207         0.711         True
  DRIFT: fill P90 covers only 74% of recent items; check what changed
  DRIFT: qc P90 covers only 72% of recent items; check what changed
```

The synthetic data plants a staffing shortfall at one warehouse in the last month, which slows fill and quality check. None of the features capture staffing, so coverage for those two stages drops, and **the drift check catches it**. That's the point of the check: it tells you when the alerts can't be trusted, and where to look.

## Outputs

All outputs go to `artifacts/`, which git ignores.

| Output | Written by | Contents |
| --- | --- | --- |
| `models/<stage>.pkl` and `models/metrics.json` | train | One P90 model per stage and its test metrics |
| `early_warning.duckdb` → `stage_model_metrics` | train | Metrics appended per training run, for tracking drift over time |
| `early_warning.duckdb` → `stage_alerts` | score | Every open line item: stage, hours so far, predicted P90, tolerance, alert and reason |

## Taking it to production

- Build the stage timestamps from order and warehouse events in the warehouse (dbt models work well for this), and score them on a schedule, such as before each shift.
- Show alerts on an operations dashboard grouped by warehouse and stage. Email the lead only when a stage's alert rate jumps.
- Add the signals the drift check points to, such as staffing levels, carrier capacity and inventory stockouts, as features once they're available.
- Before launch, have stakeholders sign off that the features make sense and that the tolerances match the real service promises.

## Data

`scripts/generate_synthetic_orders.py` creates fictional line items across three warehouses and four product types. Stage times depend on queue size, timing, approvals, cold-chain handling and a long-tailed noise term. No real data is included.
