# Forward test

Generated 2026-11-29 18:48 UTC · forward period from 2026-11-27 · model frozen on climate days up to 2026-11-25 (21 station x decision fits in `forward_fits.json`).

The bot logs the latest forecast runs and live quotes at each decision time. Here the frozen model and the market are scored on the same snapshots once each day settles. The model was trained on older forecasts (fixed one- or two-day-old runs) than it now receives, so its spread is probably too wide; that works against the model.

## So far

5 scored city-day-decisions over 1 dates (latest 2026-11-27).

**Preliminary:** fewer than 28 dates. Read the numbers below as a progress check, not a verdict.

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| NGR model | 1.6574 | 0.8553 | 0.1203 |
| Market (proportional) | 1.1665 | 0.7085 | 0.0810 |
| Blend (p_used) | 1.2626 | 0.7142 | 0.0854 |

## Model vs market (paired by date)

Needs at least 3 dates.

Edge-bucket slope: needs at least 10 dates.

By decision time (log loss):

| decision | city-days | NGR model | Market (proportional) | Blend (p_used) |
|---|---|---|---|---|
| Day before, 23:20 UTC | 5 | 1.6574 | 1.1665 | 1.2626 |
| Day before, 15:20 UTC | 0 |  |  |  |
| Same day, 12:20 UTC | 0 |  |  |  |

## Snapshot coverage

A slot counts when a snapshot run started within 3 hours after the decision time.

| decision | slots due | slots with a run | median minutes late |
|---|---|---|---|
| Day before, 23:20 UTC | 3 | 3 | 34 |
| Day before, 15:20 UTC | 2 | 0 |  |
| Same day, 12:20 UTC | 2 | 0 |  |

## Not scored

- Events waiting to settle: 12
- no forecast: 1
- no run in slot: 12

Official highs in the backfill run through 2026-11-28; the recent-bias feature uses them. Refresh with `kweather forward --refresh`.
