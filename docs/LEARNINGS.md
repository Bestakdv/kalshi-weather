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

### Retries with exponential backoff (Phase 1)
Web APIs fail now and then: a 429 means "you're asking too fast", and a 5xx means the server had a problem. The fix is to wait and try again, doubling the wait each time (1 s, 2 s, 4 s), so a struggling server isn't hammered. If the server sends a `Retry-After` header, we wait exactly that long instead (capped at 60 s). Other 4xx errors such as 400 or 404 mean *our* request is wrong, so retrying won't help: those fail immediately with the URL in the error.

### Testing code that sleeps or talks to the network (Phase 1)
The HTTP, Kalshi and ntfy clients take `session`, `sleep` and `clock` as constructor arguments ("dependency injection"). Real code gets `requests.Session()`, `time.sleep` and `time.monotonic`. Tests pass fakes: a session that returns canned responses, and a clock that only moves when the fake `sleep` is called. So the tests run in milliseconds, never touch the internet, and can assert things like "it waited 1, 2, then 4 seconds".

### Fixtures (Phase 1)
A fixture is a saved copy of a real API response, trimmed down and stored in `tests/kalshi/fixtures/`. Tests parse these instead of calling Kalshi, so they check our code against the real response shape and give the same result on every run, even if the API is down.

### Why the reusable subpackages import nothing from the project (Phase 1)
`kalshi_client` and `ntfy` don't import anything else from `kweather`, and a test enforces that. They can be copied into another project unchanged. It's also why `kalshi_client` has its own small retry loop instead of using `kweather/http.py`.

## Verified facts

| Date | Fact | Source |
|---|---|---|
| 2026-11-26 | KXHIGHNY: `fee_type` "quadratic", `fee_multiplier` 1, settlement source The Weather Company | [Kalshi API, series KXHIGHNY](https://external-api.kalshi.com/trade-api/v2/series/KXHIGHNY) (public, no login) |
| 2026-11-23 | Climate day is midnight to midnight local standard time | [NWSI 10-1004](https://www.weather.gov/media/directives/010_pdfs/pd01010004curr.pdf) |
| 2026-11-23 | Market's implied high beat NBM by about 10% (RMSE) | [Crosier 2026](https://arxiv.org/html/2609.23969v1) |
| 2026-11-23 | Open-Meteo Historical Forecast stitches the first hours of each run; Previous Runs gives fixed-lead forecasts | [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) |
| 2026-11-26 | GitHub Free: $12/month of Actions compute for private repos (Linux 2-core $0.006/min, so about 2,000 min); free for public repos | [Actions billing](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions) |
| 2026-11-26 | GitHub Free offers Pages only for public repos | [GitHub's plans](https://docs.github.com/en/get-started/learning-about-github/githubs-plans) |
| 2026-11-26 | KXHIGHNY, KXHIGHCHI, KXHIGHMIA, KXHIGHAUS (live) and 2025 KXHIGHNY (historical) all use one 0–1 band with step 0.01: no sub-cent prices on KXHIGH | Live and historical market endpoints |
| 2026-11-26 | Market `status` reads "active" for live markets and "finalized" for settled ones, even though the `/markets` status *filter* takes open/closed/settled | Live calls; [Get markets](https://docs.kalshi.com/api-reference/market/get-markets) |
| 2026-11-26 | `/series?category=Climate and Weather` returns every series in one response, with no cursor | Live call |
| 2026-11-26 | KXHIGHNY prices are whole cents: `price_ranges` = one band 0–1 with step 0.01 (`price_level_structure` "linear_cent"). Docs say `price_ranges` is the source of truth, not the label | Live market KXHIGHNY-26NOV27-T64; [fixed-point docs](https://docs.kalshi.com/getting_started/fixed_point_migration) |
| 2026-11-26 | Contract counts can be fractional (book level `"110.01"`, `yes_ask_size_fp` `"3487.01"`), so counts are `Decimal`, not `int` | Live order book for KXHIGHNY-26NOV27-T64 |
| 2026-11-26 | Order book returns bids only, ascending by price (best bid last); YES ask = 1 − best NO bid | [Get market orderbook](https://docs.kalshi.com/api-reference/market/get-market-orderbook) |
| 2026-11-26 | `/markets` pagination: `limit` max 1000; the last page returns `cursor: ""` | [Get markets](https://docs.kalshi.com/api-reference/market/get-markets) and live call |
| 2026-11-26 | Historical cutoff `market_settled_ts` = 2026-09-27 (moves forward over time) | Live `GET /historical/cutoff`; [historical data](https://docs.kalshi.com/getting_started/historical_data) |
| 2026-11-26 | Historical candles use bare field names (`close`, `volume`); live candles use `close_dollars`, `volume_fp`. A live candle with no trades has only `price.previous_dollars` | [Historical candlesticks](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks.md), [live candlesticks](https://docs.kalshi.com/api-reference/market/get-market-candlesticks), live calls |
| 2026-11-26 | The live endpoints (`/markets/{ticker}` and the series candles path) still returned 200 with real data for KXHIGHNY-26SEP25-T74, which settled one day before the cutoff. Docs say pre-cutoff candles are "only available via" the historical path, so the client routes by the cutoff timestamp. For an old market (KXHIGHNY-25JAN15-B31.5, settled Jan 2025) both live endpoints return **404** and the historical market and candle endpoints return 200. The client routes by cutoff and retries the other path once on a 404 | Live calls; [live candlesticks](https://docs.kalshi.com/api-reference/market/get-market-candlesticks) |
| 2026-11-26 | Unauthenticated read rate limits are not published ("subject to separate limits"); back off exponentially on 429 | [Rate limits](https://docs.kalshi.com/getting_started/rate_limits.md) |
| 2026-11-26 | ntfy JSON publish goes to the root URL `https://ntfy.sh/` with `topic` in the body; messages over 4096 bytes become attachments; ntfy.sh allows 250 messages/day; titles over 1 KB or tags over 512 bytes are rejected with HTTP 400 | [ntfy publish docs](https://docs.ntfy.sh/publish/) |
| 2026-11-26 | Series `fee_type` values: `quadratic`, `quadratic_with_maker_fees`, `quadratic_with_combo_maker_fees`, `flat`. Our code treats only `quadratic` as maker-fee-free and refuses the others | [Get series](https://docs.kalshi.com/api-reference/market/get-series) |
| 2026-11-26 | Kalshi's own fee accounting rounds per fill to sub-cent precision with a rebate accumulator; we use the conservative whole-cent ceiling per order, which can only overstate fees | [Fee rounding](https://docs.kalshi.com/getting_started/fee_rounding) |
| 2026-11-26 | Kalshi event deep link: `https://kalshi.com/markets/{series_lower}/{event_lower}` (e.g. `/markets/kxhighny/kxhighny-26nov27`) redirects to the canonical event page; the bare `/markets/{series_lower}` opens the current day's event | Checked by hand in a browser |
| 2026-11-26 | Latest GitHub Actions: `actions/checkout` v7, `actions/setup-python` v7 | GitHub releases API |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-26 | Repo starts private and goes public before the dashboard phase | Keep work private while building; Pages and a visible track record need a public repo |
| 2026-11-26 | Only code, README, reports and this file are pushed; the build spec and research notes stay local | Keep the repo focused on the project itself |
| 2026-11-26 | Commits use GitHub's noreply email | Commit emails become public when the repo does |

## Surprises

- Kalshi moved settlement from the NWS Daily Climate Report to The Weather Company in mid-August 2026, but the market rules still name the station by its NWS code (e.g. `CLINYC` = Central Park).

- The `°` sign in market subtitles turns into `Â°` if the response bytes are decoded with the wrong encoding (Windows defaults to cp1252). A check comparing the subtitle to the strike would then fail everywhere. All HTTP code decodes the raw bytes as UTF-8 explicitly.
- Money math uses `Decimal`, not `float`: 0.07 × 100 × 0.5 × 0.5 should be exactly $1.75, but floating-point error can make it slightly more, and rounding up then charges $1.76.

## Paper trading log

(Starts in Phase 7.)
