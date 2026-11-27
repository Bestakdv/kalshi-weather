# Learnings

A running log of what this project taught me: concepts in plain language, facts checked against official sources (with date and link), decisions and why they were made, and surprises. Updated as the project goes.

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

### Retries with exponential backoff
Web APIs fail now and then: a 429 means "you're asking too fast", and a 5xx means the server had a problem. The fix is to wait and try again, doubling the wait each time (1 s, 2 s, 4 s), so a struggling server isn't hammered. If the server sends a `Retry-After` header, we wait exactly that long instead (capped at 60 s). Other 4xx errors such as 400 or 404 mean *our* request is wrong, so retrying won't help: those fail immediately with the URL in the error.

### Testing code that sleeps or talks to the network
The HTTP, Kalshi and ntfy clients take `session`, `sleep` and `clock` as constructor arguments ("dependency injection"). Real code gets `requests.Session()`, `time.sleep` and `time.monotonic`. Tests pass fakes: a session that returns canned responses, and a clock that only moves when the fake `sleep` is called. So the tests run in milliseconds, never touch the internet, and can assert things like "it waited 1, 2, then 4 seconds".

### Fixtures
A fixture is a saved copy of a real API response, trimmed down and stored in `tests/kalshi/fixtures/`. Tests parse these instead of calling Kalshi, so they check our code against the real response shape and give the same result on every run, even if the API is down.

### Why the reusable subpackages import nothing from the project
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
| 2026-11-26 | 50 series match `^KXHIGH[A-Z]+$`. They include US cities under `KXHIGHT*` (Phoenix, DC, Boston…), international ones (London, Tokyo… no CLI code), an hourly NYC series, a national "US high" series and old NWS-settled Houston/Denver series. Discovery filters on `frequency == "daily"`, exactly one CLI code in the rules, and recent volume | Live `GET /series?category=Climate and Weather` |
| 2026-11-26 | Recent volume per series: `/markets?series_ticker=…&min_close_ts=<7 days ago>` returns that week's markets (e.g. KXHIGHTPHX: 54 markets, ~219k contracts); inactive series return none | Live calls |
| 2026-11-26 | Settlement switched to The Weather Company starting with the **climate day of 2026-08-14**: the last NWS-rules market closed 2026-08-14 04:59Z (for Aug 13) and the first TWC market closed 2026-08-15 05:00Z, for all five cities checked. Close times also moved from :59 to :00. This settles the Aug 14 vs Aug 27 disagreement between secondary sources | Live `GET /historical/markets` rules text |
| 2026-11-26 | Market history: NYC and Chicago from Aug 2021, Miami from May 2023, Los Angeles from Jan 2025, San Francisco from Jan 2026 (about 9.6k, 9.6k, 7.4k, 3.8k and 1.5k settled markets before the cutoff) | Live `GET /historical/markets` |
| 2026-11-26 | Event-level candles (`/series/{s}/events/{e}/candlesticks`) return all of an event's markets in one call, but only for events after the historical cutoff; older events return an empty list, so they need per-market historical candle calls | Live calls |
| 2026-11-26 | Open-Meteo forecast model ids that work: `gfs_seamless`, `ecmwf_ifs025`, `icon_seamless`, `gem_seamless`; multi-model responses use keys like `temperature_2m_gfs_seamless`; no run time in the response | [Forecast API](https://open-meteo.com/en/docs), live call |
| 2026-11-26 | Model run times come from `https://api.open-meteo.com/data/<dir>/static/meta.json` (`last_run_initialisation_time`, `last_run_availability_time`, unix seconds). Working dirs: `ncep_gfs025`, `ecmwf_ifs025`, `dwd_icon`, `cmc_gem_gdps`, `ncep_nbm_conus` | Live calls |
| 2026-11-26 | GEM's metadata at `cmc_gem_gdps` stopped updating on 2026-05-26 even though GEM forecasts are current; the live directory is `cmc_gem_gdps_15km`. Ensemble run times live at `ncep_gefs025` and `ecmwf_ifs025_ensemble`. The snapshot now notes any model run older than 48 hours | Live calls |
| 2026-11-26 | When only one model is requested, Open-Meteo drops the model suffix from keys (`temperature_2m`, `temperature_2m_member01`); the client adds it back | Live call |
| 2026-11-26 | Previous Runs: `temperature_2m_previous_dayN` is "the value predicted 24 hours before valid time" × N. For NYC, GFS/ECMWF/ICON/GEM are empty on 2024-01-15 but complete from 2024-02-15; NBM is empty through mid-2024 and complete by 2025-01-15 | [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api), live calls |
| 2026-11-26 | Ensemble API (`ensemble-api.open-meteo.com/v1/ensemble`): request `models=gfs025,ecmwf_ifs025`, but response keys say `ncep_gefs025` (control + 30 members) and `ecmwf_ifs025_ensemble` (control + 50), e.g. `temperature_2m_member01_ncep_gefs025`; about 3 days of history | [Ensemble API](https://open-meteo.com/en/docs/ensemble-api), live call |
| 2026-11-26 | Open-Meteo free tier: non-commercial only, < 600 calls/min, 5,000/hour, 10,000/day, no API key | [Open-Meteo terms](https://open-meteo.com/en/terms) |
| 2026-11-26 | IEM CLI JSON: `json/cli.py?station=KNYC&year=2026` → `{"results": [...]}` with `valid`, `high`, `low`, …; missing is `"M"`, trace `"T"` | [IEM cli.py help](https://mesonet.agron.iastate.edu/json/cli.py?help), live call |
| 2026-11-26 | IEM raw METAR: `cgi-bin/request/asos.py?station=NYC&data=metar&sts=…Z&ets=…Z&tz=Etc/UTC&format=onlycomma&latlon=no&report_type=3` returns `station,valid,metar` CSV (3-letter id, no K) | Live call |
| 2026-11-26 | NWS station API `api.weather.gov/stations/KNYC`: name "New York City, Central Park", GeoJSON coordinates `[lon, lat]`, elevation in metres, `timeZone` "America/New_York"; a User-Agent is required | [NWS API docs](https://www.weather.gov/documentation/services-web-api), live call |
| 2026-11-26 | Latest GitHub Actions: `actions/checkout` v7, `actions/setup-python` v7 | GitHub releases API |
| 2026-11-27 | `/historical/markets?series_ticker=…` ignores `min_close_ts` and returns the series' whole history (about 10 pages for NYC), so the client filters by close time itself | Live calls |
| 2026-11-27 | Market rules before the 2026-08-14 switch cite no `(CLIxxx)` code; they name the station in words ("Central Park, New York"). The backfill only skips a market when a cited code differs from the series' station | Live `GET /historical/markets` |
| 2026-11-27 | 25 winning NYC markets from Jan–Feb 2025 have no `strike_type` or strikes; the `yes_sub_title` still names the bracket, so the backfill falls back to it | Live `GET /historical/markets` |
| 2026-11-27 | Historical candles skip hours with no change (14–34 per market instead of about 38), so the market price at a decision time is the last candle at or before it, with no age limit | Live historical candle calls |
| 2026-11-27 | IEM climate reports start in early 2002 for KNYC, KMIA, KLAX and KSDF, and in 2012 for KMDW (Chicago Midway) | Live `json/cli.py` calls |
| 2026-11-27 | The CLI high fell inside Kalshi's winning bracket on 2,859 of 2,860 city-days (2025-01 to 2026-11). The one miss, Miami 2026-08-29 (CLI 85 °F, Kalshi 90–91 °F), came after the switch to The Weather Company | Backfill summary |

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-26 | Repo starts private and goes public before the dashboard is built | Keep work private while building; Pages and a visible track record need a public repo |
| 2026-11-26 | Only code, README, reports and this file are pushed; planning notes stay local | Keep the repo focused on the project itself |
| 2026-11-26 | Commits use GitHub's noreply email | Commit emails become public when the repo does |
| 2026-11-27 | Training forecasts come from Open-Meteo's Previous Runs API, using the freshest run that was already published at each decision time | Training on forecasts made after the decision would make the model look better than it really is |
| 2026-11-27 | The recent-bias feature only uses official highs that were published by decision time (two days back for day-before decisions, one day back for same-day ones) | The official high comes out the morning after; using yesterday's high at 23:20 UTC the day before would leak it |
| 2026-11-27 | NBM is left out of the first model | It has gaps before 2025 and changed version on 2026-04-30, which would bias a model trained across the change |
| 2026-11-27 | Backtest data lives in `~/.kweather/`, outside the synced project folder | About 17k cached responses and large CSVs don't belong in cloud sync or git |

## Surprises

- Kalshi moved settlement from the NWS Daily Climate Report to The Weather Company in mid-August 2026, but the market rules still name the station by its NWS code (e.g. `CLINYC` = Central Park).

- The `°` sign in market subtitles turns into `Â°` if the response bytes are decoded with the wrong encoding (Windows defaults to cp1252). A check comparing the subtitle to the strike would then fail everywhere. All HTTP code decodes the raw bytes as UTF-8 explicitly.
- Money math uses `Decimal`, not `float`: 0.07 × 100 × 0.5 × 0.5 should be exactly $1.75, but floating-point error can make it slightly more, and rounding up then charges $1.76.

- The first live snapshot passed every unit test and still logged GEM with a run time six months old. The fixtures were real but old, so only a live run could catch a data source that quietly moved. Every data pipeline now gets one live run and a look at the actual numbers before it ships.
- GEFS (GFS's 31-member ensemble) ran 2–7 °F warmer than deterministic GFS for NYC during an overnight warm front. The hours line up, so it's a real model difference, not a parsing bug. That's why both are recorded and the model will learn how much to trust each.
- NYC's Nov 27 high is forecast for around 4 AM, during the night, not the afternoon. Highs don't always happen in the afternoon, which is one more reason the climate-day window matters.
- The first backtest required a two-sided quote on every bracket before scoring the market, and that threw out 59% of city-days. Dead tail brackets quoted 0¢ bid / 1¢ ask are normal, and more brackets die as the day gets closer, so the days that survived were the uncertain ones. The market looked worse on the morning of the day than the evening before, which is backwards. Scoring now treats a missing bid as 0¢ and a missing ask as 100¢ (a 0/1¢ tail counts as 0.5¢), and only an empty or crossed book drops an event. Whenever an evaluation drops rows, check that the drop isn't concentrated in one group.

## Data collection

- **2026-11-26 23:54Z:** first scheduled-workflow snapshot committed to the `data` branch (status ok, 60 markets across Chicago, Los Angeles, Miami, NYC and San Francisco; 33 s of snapshot time). From here the bot records quotes, order books, forecasts and ensemble members at 12:20, 15:20, 19:20 and 23:20 UTC.

## Paper trading log

(Starts once alerts are live.)
