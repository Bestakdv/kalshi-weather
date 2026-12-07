# Forward test

Generated 2026-12-07 02:22 UTC · forward period from 2026-11-27 · model frozen on climate days up to 2026-11-25 (27 station x decision fits in `forward_fits.json`).

The bot logs the latest forecast runs and live quotes at each decision time. Here the frozen model and the market are scored on the same snapshots once each day settles. The model was trained on older forecasts (fixed one- or two-day-old runs) than it now receives, so its spread is probably too wide; that works against the model.

## So far

95 scored city-day-decisions over 9 dates (latest 2026-12-05).

**Preliminary:** fewer than 28 dates. Read the numbers below as a progress check, not a verdict.

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| NGR model | 1.4571 | 0.7593 | 0.1103 |
| Market (proportional) | 0.9937 | 0.5713 | 0.0712 |
| Blend (p_used) | 1.1395 | 0.6327 | 0.0842 |

## Model vs market (paired by date)

| comparison | days | mean daily difference | 95% CI | DM statistic | DM p-value |
|---|---|---|---|---|---|
| blend minus market | 9 | 0.1419 | [0.1215, 0.1641] | 5.3415 | 0.0007 |
| NGR minus market | 9 | 0.4519 | [0.3765, 0.5404] | 6.6776 | 0.0002 |

Negative differences favor the model. CIs come from a 7-day moving-block bootstrap; the Diebold-Mariano test uses the Harvey-Leybourne-Newbold correction.

Edge-bucket slope: needs at least 10 dates.

By decision time (log loss):

| decision | city-days | NGR model | Market (proportional) | Blend (p_used) |
|---|---|---|---|---|
| Day before, 23:20 UTC | 45 | 1.4235 | 0.9675 | 1.1040 |
| Day before, 15:20 UTC | 25 | 1.5624 | 0.9914 | 1.1981 |
| Same day, 12:20 UTC | 25 | 1.4122 | 1.0432 | 1.1447 |

## Snapshot coverage

A slot counts when a snapshot run started within 3 hours after the decision time.

| decision | slots due | slots with a run | median minutes late |
|---|---|---|---|
| Day before, 23:20 UTC | 11 | 11 | 1 |
| Day before, 15:20 UTC | 10 | 7 | 1 |
| Same day, 12:20 UTC | 10 | 6 | 1 |

## Not scored

- Events waiting to settle: 11
- no forecast: 9
- no run in slot: 49

Official highs in the backfill run through 2026-12-06; the recent-bias feature uses them. Refresh with `kweather forward --refresh`.
