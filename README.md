# kweather

Can public weather forecasts beat Kalshi's daily high-temperature markets? **In this project, no.** The market was the better forecaster in a historical backtest and again in a one-month live forward test.

kweather is a read-only research bot. It never places orders and needs no API keys.

## The question

Each Kalshi daily-high event splits a city's high temperature into brackets, and exactly one pays $1, so the prices work as a probability forecast. The goal was to build a second forecast from public data and check whether it adds anything to the market's.

- **Model:** nonhomogeneous Gaussian regression over four global forecast models (GFS, ECMWF, ICON, GEM), fit per station and decision time, turned into bracket probabilities.
- **Blend:** half model, half market.
- **Score:** log loss (lower is better), compared with the market date by date, with a 7-day block bootstrap for confidence intervals.
- **Bar, set before the results:** build trade alerts only if the blend matched or beat the market, or if the model's disagreements with the market predicted outcomes (an edge slope reliably above zero).

## Results

| Test | Dates scored | Market log loss | Blend log loss | Blend minus market (95% CI) | Edge slope (95% CI) |
|---|---|---|---|---|---|
| Backtest holdout, 2026-08-01 to 11-26 | 118 | 1.085 | 1.145 | +0.063 [0.037, 0.089] | −0.007 [−0.104, 0.103] |
| Live forward test, 2026-11-27 to 12-26 | 30 | 0.975 | 1.095 | +0.122 [0.091, 0.151] | −0.129 [−0.234, −0.035] |

Neither test met the bar, so trade alerts were never built.

In the forward test the market beat the blend on 27 of 30 dates and at all three decision times. The model alone did much worse than the blend (log loss 1.385). The negative edge slope means that where the model disagreed with the market, its side tended to be the wrong one.

Full reports: [backtest](reports/backtest.md) · [forward test](reports/forward.md)

![Log loss over time](reports/charts/logloss_over_time.png)

## Limits

- The forward test covers one month of late fall and early winter.
- The frozen model was trained on one- and two-day-old forecasts but received fresher ones live, so its uncertainty is probably too wide. The backtest did not have this mismatch and the model still lost.
- The recent-bias input assumes each official high is published by the next decision time. I found at least one report that was issued later than that. This kind of leak would help the model, not the market.
- Trading results are simulated, with one contract per trade, unknown order-book depth and optimistic fills for resting orders.

## How it works

1. `snapshot` records quotes, order books, forecasts and ensemble members at set times each day and stores them as CSV. GitHub Actions ran it on a schedule during the forward test.
2. `backfill` collects settled markets, hourly prices, official highs and past forecasts.
3. `backtest` refits the model month by month on data available at the time.
4. `forward` scores the frozen model against the market on the logged snapshots.

## Run it

Python 3.12 or newer.

```
pip install -e ".[dev]"
python -m kweather backfill
python -m kweather backtest
```

The snapshots behind the forward-test results are not published, because Kalshi's data terms restrict sharing its market data. The score for each city, day and decision time is in [forward_events.csv](reports/forward_events.csv).

To run a forward test of your own, record snapshots at the decision times (12:20, 15:20 and 23:20 UTC), wait for those days to settle, then score them:

```
python -m kweather snapshot --data-dir "$HOME/.kweather/snapshots"
python -m kweather backfill --skip-candles
python -m kweather forward
```

Checks: `ruff check . && ruff format --check . && mypy src && pytest -q`

What building this taught me: [docs/learnings.md](docs/learnings.md)

## Data sources

[Kalshi](https://kalshi.com) public market data, [Open-Meteo](https://open-meteo.com) (non-commercial free tier), the [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu) and the US National Weather Service.

Licensed under [MIT](LICENSE). This is a research project, not trading advice.
