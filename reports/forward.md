# Forward test

Generated 2026-12-20 21:01 UTC · forward period from 2026-11-27 · model frozen on climate days up to 2026-11-25 (33 station x decision fits in `forward_fits.json`).

The bot logs the latest forecast runs and live quotes at each decision time. Here the frozen model and the market are scored on the same snapshots once each day settles. The model was trained on older forecasts (fixed one- or two-day-old runs) than it now receives, so its spread is probably too wide; that works against the model.

## So far

305 scored city-day-decisions over 23 dates (latest 2026-12-19).

**Preliminary:** fewer than 28 dates. Read the numbers below as a progress check, not a verdict.

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| NGR model | 1.4059 | 0.7325 | 0.1084 |
| Market (proportional) | 1.0003 | 0.5538 | 0.0697 |
| Blend (p_used) | 1.1286 | 0.6101 | 0.0816 |

## Model vs market (paired by date)

| comparison | days | mean daily difference | 95% CI | DM statistic | DM p-value |
|---|---|---|---|---|---|
| blend minus market | 23 | 0.1289 | [0.0946, 0.1572] | 7.0746 | 0.0000 |
| NGR minus market | 23 | 0.4078 | [0.3300, 0.4761] | 10.0831 | 0.0000 |

Negative differences favor the model. CIs come from a 7-day moving-block bootstrap; the Diebold-Mariano test uses the Harvey-Leybourne-Newbold correction.

Edge-bucket slope: -0.175, 95% CI [-0.284, -0.055], 1830 bracket-days.

By decision time (log loss):

| decision | city-days | NGR model | Market (proportional) | Blend (p_used) |
|---|---|---|---|---|
| Day before, 23:20 UTC | 115 | 1.4239 | 0.9982 | 1.1413 |
| Day before, 15:20 UTC | 95 | 1.4462 | 1.0424 | 1.1724 |
| Same day, 12:20 UTC | 95 | 1.3438 | 0.9606 | 1.0695 |

## Snapshot coverage

A slot counts when a snapshot run started within 3 hours after the decision time.

| decision | slots due | slots with a run | median minutes late |
|---|---|---|---|
| Day before, 23:20 UTC | 24 | 24 | 1 |
| Day before, 15:20 UTC | 24 | 21 | 1 |
| Same day, 12:20 UTC | 24 | 20 | 1 |

## Not scored

- Events waiting to settle: 10
- no forecast: 42
- no run in slot: 49

Official highs in the backfill run through 2026-12-19; the recent-bias feature uses them. Refresh with `kweather forward --refresh`.
