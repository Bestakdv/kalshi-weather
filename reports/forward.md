# Forward test

Generated 2026-11-27 23:24 UTC · forward period from 2026-11-27 · model frozen on climate days up to 2026-11-25 (18 station x decision fits in `forward_fits.json`).

The bot logs the latest forecast runs and live quotes at each decision time. Here the frozen model and the market are scored on the same snapshots once each day settles. The model was trained on older forecasts (fixed one- or two-day-old runs) than it now receives, so its spread is probably too wide; that works against the model.

## So far

No settled city-day has a scored snapshot yet.

## Snapshot coverage

A slot counts when a snapshot run started within 3 hours after the decision time.

| decision | slots due | slots with a run | median minutes late |
|---|---|---|---|
| Day before, 23:20 UTC | 1 | 1 | 34 |
| Day before, 15:20 UTC | 1 | 0 |  |
| Same day, 12:20 UTC | 1 | 0 |  |

## Not scored

- Events waiting to settle: 11

Official highs in the backfill run through 2026-11-26; the recent-bias feature uses them. Refresh with `kweather backfill --skip-candles`.
