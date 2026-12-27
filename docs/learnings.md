# What I learned

This project is a read-only bot that compares a weather-forecast model with Kalshi's daily high-temperature markets. These are the things building it taught me, roughly in the order I ran into them.

## Prediction markets

**A market price is a probability, and a good one.** Each daily-high event is a ladder of temperature brackets, and exactly one pays $1. A YES price of 42¢ means the market thinks there's about a 42% chance. I went in expecting a model built from public forecasts to beat it. A 2026 study and then my own backtest both said otherwise: the crowd was the better forecaster. Treating the market as a baseline to beat, not a number to ignore, shaped every design choice after that.

**Fees decide whether an edge is real.** Kalshi's taker fee is `0.07 × price × (1 − price)` per contract, rounded up to the cent. On a 50¢ contract that's 2¢, as big as a typical disagreement between my model and the market. In my simulated trades, buying at the ask lost money in every period, in every city, and on both YES and NO.

**Rules can change under you.** In August 2026 Kalshi switched the official data source for these markets from the National Weather Service to The Weather Company. Old and new market rules read almost the same. The bot now re-checks each market's rules on every run, and the backtest tracks which settlement regime each day belongs to.

## Weather data

**The "day" isn't the calendar day.** The official daily high covers midnight to midnight in *local standard time*, even during daylight saving, so in summer it runs from 1 AM to 12:59 AM by the clock. I also found days when New York's high came at 4 AM during a warm front, not in the afternoon. Getting the window wrong quietly corrupts every label.

**Different forecast models disagree in useful ways.** I pull four global models (GFS, ECMWF, ICON, GEM). Their spread on a given day turned out to carry information: when they disagree more, the outcome is more uncertain, and the model widens its forecast to match.

## Building data pipelines

**Unit tests can't catch a data source that moved.** My first live snapshot passed every test and still logged one forecast model with a run time six months old: the provider had quietly moved its metadata. Since then, every pipeline gets one real run before I call it done, and I look at the actual numbers (ranges, counts, timestamps), not just whether it crashed.

**APIs don't always do what the docs say.** One Kalshi endpoint ignored a date filter and returned the whole history. Historical price candles skip hours when nothing changed, so "no candle this hour" doesn't mean "no market". I learned to probe an endpoint with a real request and write down what it actually did.

**Retries need backoff, and only for the right errors.** A 429 or 5xx means "try again later", so the client waits 1 s, 2 s, 4 s and so on (or exactly what the server's `Retry-After` header says). A 400 or 404 means my request is wrong, and retrying just hides the bug.

**Dependency injection makes slow code testable.** The HTTP clients take their network session, `sleep` and clock as arguments. Tests pass fakes, so they run in milliseconds, never touch the internet, and can check things like "it waited 1, 2, then 4 seconds". Saved copies of real API responses (fixtures) keep the tests honest about the real response shape.

**Small details break real systems.** Decoding responses with Windows' default encoding turned `°` into `Â°` and broke a bracket check. Doing money math in floats made a $1.75 fee round up to $1.76. Both are fixed now: raw bytes are always decoded as UTF-8, and money uses `Decimal`.

**Scheduled jobs aren't guaranteed to run on time.** GitHub Actions' cron ran my first snapshots 30 minutes to 2 hours late and skipped some slots entirely. Anything that depends on timing has to record when it actually ran and handle missing runs.

## Forecasting and statistics

**Data leakage makes a model look better than it is.** If a model trains on forecasts issued *after* the moment it's pretending to decide, it's peeking at the answer. One popular historical-forecast dataset is stitched from the first hours of each forecast run, which is almost an observation. I switched to fixed-lead forecasts and wrote tests for the cutoffs on every feature, including the official high, which isn't published until the next morning. Even then, I later found a report issued later than my cutoff assumed: a rule about *dates* is not the same as checking when each value was actually published.

**A forecast should be a distribution, not a number.** The model (nonhomogeneous Gaussian regression, a standard weather post-processing method) predicts a mean and an uncertainty, fit by minimizing CRPS, a score that rewards being both accurate and honest about uncertainty. Turning that into bracket probabilities lets me score it the same way as the market.

**Score with proper scoring rules, and test whether a difference is real.** I compare forecasters by log loss, which punishes confident mistakes hard. Weather days aren't independent, because a heat wave lasts a week. So the confidence intervals come from a block bootstrap that resamples whole weeks, plus a Diebold-Mariano test for paired forecast errors.

**How you drop data can decide the result.** My first backtest only scored the market when every bracket had both a bid and an ask. Dead brackets quoted 0¢/1¢ are normal, so 59% of days were thrown out, and the survivors were mostly the uncertain ones. The giveaway was a result that made no sense: the market looked *worse* on the morning of the day than the evening before. Now, whenever an evaluation drops rows, I count the drops per group before trusting any score.

**Walk forward, hold out, and don't touch the holdout.** The backtest refits the model monthly using only data available at the time. The last four months are a holdout I never tuned on. My model lost to the market there. Instead of tweaking it until the holdout looked better, which would just fit the model to that data, I froze the model and started a forward test on days it has never seen.

**A negative result is still a result.** In the backtest the model was well calibrated: when it said 20%, it happened about 20% of the time. It was just less sharp than traders who see the newest forecasts and live observations. Showing that clearly, with the method that showed it, was worth more to me than a backtest that looked good.

**Decide what would make you stop before you see the results.** I set the bar for building trade alerts in advance: match or beat the market, or show that the model's disagreements predict outcomes. The forward test ran for 30 dates on a frozen model. The market won on 27 of them, and where my model disagreed with it, the model was usually the one that was wrong. Because the bar was already written down, ending the project was a straightforward call instead of a search for one more tweak.
