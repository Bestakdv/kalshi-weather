# Learnings

A running log of what this project taught me: concepts in plain language, facts checked against official sources (with date and link), decisions and why they were made, and surprises. Updated before every commit point.

## Concepts

### How these markets pay out
Each Kalshi daily-high event is a ladder of brackets, for example "51–52°", "53–54°", "57° or above". Exactly one bracket pays $1 per contract and the rest pay $0. A YES price of $0.42 can be read as "the market thinks there's about a 42% chance". Brackets are whole °F, and "between" brackets include both ends, so "51–52°" pays if the official high is 51 or 52.

### The climate day is in standard time
The official daily high covers midnight to midnight **local standard time**, even in summer. During daylight saving time that's 1:00 AM to 12:59 AM on the clock. An 82° reading at 12:30 AM in July counts toward the *previous* day. Most hand-rolled models get this wrong.

### The market is a strong forecaster
A 2026 study found Kalshi's implied high was about 10% more accurate than the National Blend of Models and slightly better than an optimal blend of six public forecasts. So a model built from public forecasts starts *behind* the market on average. This project blends its probability with the market's (`p_used = w·p_model + (1−w)·p_market`) instead of trusting the model alone.

### Data leakage in weather backtests
If you train on forecasts that were made *after* the moment you pretend to decide, the model looks better than it really is. Open-Meteo's Historical Forecast API stitches together the first few hours of each forecast run, so it is almost an observation. Training a day-ahead model on it leaks the answer. The Previous Runs API gives forecasts issued a fixed number of days ahead, which is what you'd actually have had at decision time.

### Fees eat small edges
Kalshi's taker fee is `ceil_to_cent(0.07 × contracts × price × (1 − price))`. One contract at 50¢ costs 2¢ in fees, which is as large as a typical edge. Resting limit orders (maker orders) appear to pay no fee on weather markets.

## Verified facts

| Date | Fact | Source |
|---|---|---|
| 2026-11-26 | KXHIGHNY: `fee_type` "quadratic", `fee_multiplier` 1, settlement source The Weather Company | [Kalshi API, series KXHIGHNY](https://external-api.kalshi.com/trade-api/v2/series/KXHIGHNY) (public, no login) |
| 2026-11-23 | Climate day is midnight to midnight local standard time | [NWSI 10-1004](https://www.weather.gov/media/directives/010_pdfs/pd01010004curr.pdf) |
| 2026-11-23 | Market's implied high beat NBM by about 10% (RMSE) | [Crosier 2026](https://arxiv.org/html/2609.23969v1) |
| 2026-11-23 | Open-Meteo Historical Forecast stitches the first hours of each run; Previous Runs gives fixed-lead forecasts | [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) |
| 2026-11-26 | GitHub Free: $12/month of Actions compute for private repos (Linux 2-core $0.006/min, so about 2,000 min); free for public repos | [Actions billing](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions) |
| 2026-11-26 | GitHub Free offers Pages only for public repos | [GitHub's plans](https://docs.github.com/en/get-started/learning-about-github/githubs-plans) |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-26 | Repo starts private and goes public before the dashboard phase | Keep work private while building; Pages and a visible track record need a public repo |
| 2026-11-26 | Only code, README, reports and this file are pushed; the build spec and research notes stay local | Keep the repo focused on the project itself |
| 2026-11-26 | Commits use GitHub's noreply email | Commit emails become public when the repo does |

## Surprises

- Kalshi moved settlement from the NWS Daily Climate Report to The Weather Company in mid-August 2026, but the market rules still name the station by its NWS code (e.g. `CLINYC` = Central Park).

## Paper trading log

(Starts in Phase 7.)
