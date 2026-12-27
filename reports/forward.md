# Forward test

Generated 2026-12-27 21:23 UTC · forward period from 2026-11-27 · model frozen on climate days up to 2026-11-25 (33 station x decision fits in `forward_fits.json`).

The bot logs the latest forecast runs and live quotes at each decision time. Here the frozen model and the market are scored on the same snapshots once each day settles. The model was trained on older forecasts (fixed one- or two-day-old runs) than it now receives, so its spread is probably too wide; that works against the model.

## So far

410 scored city-day-decisions over 30 dates (latest 2026-12-26).

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| NGR model | 1.3846 | 0.7163 | 0.1047 |
| Market (proportional) | 0.9745 | 0.5437 | 0.0668 |
| Blend (p_used) | 1.0954 | 0.5957 | 0.0778 |

## Model vs market (paired by date)

| comparison | days | mean daily difference | 95% CI | DM statistic | DM p-value |
|---|---|---|---|---|---|
| blend minus market | 30 | 0.1219 | [0.0905, 0.1505] | 5.9338 | 0.0000 |
| NGR minus market | 30 | 0.4114 | [0.3317, 0.4881] | 8.7973 | 0.0000 |

Negative differences favor the model. CIs come from a 7-day moving-block bootstrap; the Diebold-Mariano test uses the Harvey-Leybourne-Newbold correction.

Edge-bucket slope: -0.129, 95% CI [-0.234, -0.035], 2460 bracket-days.

By decision time (log loss):

| decision | city-days | NGR model | Market (proportional) | Blend (p_used) |
|---|---|---|---|---|
| Day before, 23:20 UTC | 150 | 1.4180 | 0.9844 | 1.1213 |
| Day before, 15:20 UTC | 130 | 1.4292 | 1.0249 | 1.1459 |
| Same day, 12:20 UTC | 130 | 1.3013 | 0.9127 | 1.0150 |

## Snapshot coverage

A slot counts when a snapshot run started within 3 hours after the decision time.

| decision | slots due | slots with a run | median minutes late |
|---|---|---|---|
| Day before, 23:20 UTC | 31 | 31 | 1 |
| Day before, 15:20 UTC | 31 | 28 | 1 |
| Same day, 12:20 UTC | 31 | 27 | 1 |

## Not scored

- Events waiting to settle: 10
- no forecast: 57
- no run in slot: 49

Official highs in the backfill run through 2026-12-26; the recent-bias feature uses them. Refresh with `kweather forward --refresh`.
