# Forward test

Generated 2026-11-29 19:29 UTC · forward period from 2026-11-27 · model frozen on climate days up to 2026-11-25 (24 station x decision fits in `forward_fits.json`).

The bot logs the latest forecast runs and live quotes at each decision time. Here the frozen model and the market are scored on the same snapshots once each day settles. The model was trained on older forecasts (fixed one- or two-day-old runs) than it now receives, so its spread is probably too wide; that works against the model.

## So far

10 scored city-day-decisions over 2 dates (latest 2026-11-28).

**Preliminary:** fewer than 28 dates. Read the numbers below as a progress check, not a verdict.

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| NGR model | 1.3950 | 0.7467 | 0.1069 |
| Market (proportional) | 1.0191 | 0.5998 | 0.0722 |
| Blend (p_used) | 1.1207 | 0.6273 | 0.0796 |

## Model vs market (paired by date)

Needs at least 3 dates.

Edge-bucket slope: needs at least 10 dates.

By decision time (log loss):

| decision | city-days | NGR model | Market (proportional) | Blend (p_used) |
|---|---|---|---|---|
| Day before, 23:20 UTC | 10 | 1.3950 | 1.0191 | 1.1207 |
| Day before, 15:20 UTC | 0 |  |  |  |
| Same day, 12:20 UTC | 0 |  |  |  |

## Snapshot coverage

A slot counts when a snapshot run started within 3 hours after the decision time.

| decision | slots due | slots with a run | median minutes late |
|---|---|---|---|
| Day before, 23:20 UTC | 3 | 3 | 34 |
| Day before, 15:20 UTC | 3 | 0 |  |
| Same day, 12:20 UTC | 3 | 0 |  |

## Not scored

- Events waiting to settle: 12
- no forecast: 2
- no run in slot: 24

Official highs in the backfill run through 2026-11-28; the recent-bias feature uses them. Refresh with `kweather forward --refresh`.
