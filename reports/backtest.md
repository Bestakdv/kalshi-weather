# Backtest results

Generated 2026-11-27 22:31 UTC · config hash `db19cda19e91` · trial 3 in `trials.csv`.

Every settled daily-high market is scored at three decision times. The model is refit monthly on days whose official high was already published, forecasts come from runs that were available at decision time, and market prices come from the last hourly candle at or before decision time. The final holdout is every event from 2026-08-01 on; nothing was tuned on it.

## Verdict on the holdout

**Does not pass** the pre-agreed bar for building alerts: blend log loss is above the market's and the edge-slope CI does not lie above 0.

| comparison | days | mean daily difference | 95% CI | DM statistic | DM p-value |
|---|---|---|---|---|---|
| blend minus market | 118 | 0.0631 | [0.0366, 0.0889] | 6.1176 | 0.0000 |
| NGR minus market | 118 | 0.2233 | [0.1610, 0.2826] | 9.9795 | 0.0000 |

Edge-bucket slope (holdout): -0.007, 95% CI [-0.104, 0.103], 9342 bracket-days.

Negative differences favor the model. CIs come from a 7-day moving-block bootstrap (2,000 resamples); the Diebold-Mariano test uses the Harvey-Leybourne-Newbold correction.

## Data

- Scored city-day-decisions: 8238 (with a usable market price: 7438; holdout 1557).
- Stations: KLAX, KMDW, KMIA, KNYC, KSDF.
- Date range: 2025-02-01 to 2026-11-26.
- Monthly fits: 330.
- Skipped events: {'non_tiling_event': 1}.

## Scores: Holdout (2026-08-01 on)

All decision times together:

| forecaster | log loss | Brier | RPS | CRPS (°F) | Brier skill vs climatology | Brier skill vs market |
|---|---|---|---|---|---|---|
| Climatology | 2.2819 | 1.0609 | 0.2197 | 3.5880 | 0.0000 | -0.8216 |
| Raw model mean | 1.6127 | 0.7985 | 0.1323 | 1.5376 | 0.2473 | -0.3712 |
| NGR model | 1.3012 | 0.6779 | 0.0966 | 1.0978 | 0.3610 | -0.1641 |
| Market (proportional) | 1.0848 | 0.5824 | 0.0751 |  | 0.4510 | 0.0000 |
| Market (power) | 1.0852 | 0.5827 | 0.0750 |  | 0.4507 | -0.0006 |
| Blend (p_used) | 1.1448 | 0.6066 | 0.0802 |  | 0.4282 | -0.0416 |

**Day before, 23:20 UTC** (562 city-days)

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| Climatology | 2.3061 | 1.0695 | 0.2223 |
| Raw model mean | 1.6108 | 0.8034 | 0.1329 |
| NGR model | 1.3463 | 0.6982 | 0.1014 |
| Market (proportional) | 1.0934 | 0.5848 | 0.0750 |
| Market (power) | 1.0924 | 0.5843 | 0.0750 |
| Blend (p_used) | 1.1710 | 0.6169 | 0.0820 |

**Day before, 15:20 UTC** (432 city-days)

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| Climatology | 2.2201 | 1.0387 | 0.2130 |
| Raw model mean | 1.5785 | 0.7933 | 0.1301 |
| NGR model | 1.3385 | 0.6923 | 0.1013 |
| Market (proportional) | 1.1770 | 0.6190 | 0.0835 |
| Market (power) | 1.1779 | 0.6190 | 0.0834 |
| Blend (p_used) | 1.2214 | 0.6384 | 0.0876 |

**Same day, 12:20 UTC** (563 city-days)

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| Climatology | 2.3053 | 1.0693 | 0.2222 |
| Raw model mean | 1.6407 | 0.7977 | 0.1335 |
| NGR model | 1.2276 | 0.6466 | 0.0882 |
| Market (proportional) | 1.0055 | 0.5518 | 0.0687 |
| Market (power) | 1.0068 | 0.5532 | 0.0687 |
| Blend (p_used) | 1.0600 | 0.5719 | 0.0726 |

## Scores: Development (before 2026-08-01)

All decision times together:

| forecaster | log loss | Brier | RPS | CRPS (°F) | Brier skill vs climatology | Brier skill vs market |
|---|---|---|---|---|---|---|
| Climatology | 2.2908 | 1.0712 | 0.2266 | 3.7895 | 0.0000 | -0.6907 |
| Raw model mean | 1.7171 | 0.8295 | 0.1531 | 1.7257 | 0.2257 | -0.3091 |
| NGR model | 1.4307 | 0.7161 | 0.1158 | 1.2953 | 0.3316 | -0.1301 |
| Market (proportional) | 1.2134 | 0.6336 | 0.0895 |  | 0.4085 | 0.0000 |
| Market (power) | 1.2079 | 0.6319 | 0.0891 |  | 0.4101 | 0.0027 |
| Blend (p_used) | 1.2544 | 0.6499 | 0.0946 |  | 0.3934 | -0.0256 |

**Day before, 23:20 UTC** (2179 city-days)

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| Climatology | 2.3200 | 1.0821 | 0.2301 |
| Raw model mean | 1.7617 | 0.8457 | 0.1606 |
| NGR model | 1.4931 | 0.7379 | 0.1244 |
| Market (proportional) | 1.2390 | 0.6472 | 0.0921 |
| Market (power) | 1.2352 | 0.6462 | 0.0918 |
| Blend (p_used) | 1.2977 | 0.6679 | 0.0997 |

**Day before, 15:20 UTC** (1519 city-days)

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| Climatology | 2.2065 | 1.0400 | 0.2168 |
| Raw model mean | 1.7364 | 0.8363 | 0.1568 |
| NGR model | 1.5053 | 0.7447 | 0.1264 |
| Market (proportional) | 1.3376 | 0.6808 | 0.1020 |
| Market (power) | 1.3347 | 0.6801 | 0.1018 |
| Blend (p_used) | 1.3576 | 0.6901 | 0.1060 |

**Same day, 12:20 UTC** (2183 city-days)

| forecaster | log loss | Brier | RPS |
|---|---|---|---|
| Climatology | 2.3202 | 1.0821 | 0.2300 |
| Raw model mean | 1.6590 | 0.8086 | 0.1431 |
| NGR model | 1.3164 | 0.6743 | 0.0999 |
| Market (proportional) | 1.1014 | 0.5873 | 0.0783 |
| Market (power) | 1.0925 | 0.5841 | 0.0775 |
| Blend (p_used) | 1.1394 | 0.6039 | 0.0818 |

## Development-period comparisons

| comparison | days | mean daily difference | 95% CI | DM statistic | DM p-value |
|---|---|---|---|---|---|
| blend minus market | 546 | 0.0405 | [0.0285, 0.0527] | 7.4235 | 0.0000 |
| NGR minus market | 546 | 0.2172 | [0.1847, 0.2517] | 15.9122 | 0.0000 |

Edge-bucket slope (development): 0.087, 95% CI [0.038, 0.139].

## Calibration

![Reliability](charts/reliability.png)

![PIT histogram](charts/pit.png)

![Edge-bucket slope](charts/edge_slope.png)

![Log loss over time](charts/logloss_over_time.png)

## Trading simulation

One contract per qualifying bracket under the live edge rules (fees included, minimum edge after fees, never both sides of a bracket). Taker trades fill at the ask at decision time. Maker trades rest one cent inside the spread and count as filled only if an hourly candle that starts after the decision and ends by the cancel-by time shows a trade at the limit or better; queue position is ignored, so maker results are optimistic. Order-book depth is unknown, so the visible-size rule is not applied. Brackets on books quoted only at 1¢/99¢ are excluded.

![P&L](charts/pnl.png)

By period and variant:

| period | variant | trades | win rate | P&L ($) | P&L per trade ($) |
|---|---|---|---|---|---|
| development | maker | 8763 | 0.488 | 87.960 | 0.010 |
| development | taker | 8870 | 0.427 | -138.520 | -0.016 |
| holdout | maker | 1194 | 0.369 | -15.370 | -0.013 |
| holdout | taker | 2708 | 0.312 | -89.010 | -0.033 |

By city (holdout and development together):

| variant | icao | trades | win rate | P&L ($) | P&L per trade ($) |
|---|---|---|---|---|---|
| maker | KLAX | 2412 | 0.487 | 14.490 | 0.006 |
| maker | KMDW | 2549 | 0.475 | 9.280 | 0.004 |
| maker | KMIA | 2169 | 0.508 | 44.970 | 0.021 |
| maker | KNYC | 2514 | 0.455 | 15.850 | 0.006 |
| maker | KSDF | 313 | 0.262 | -12.000 | -0.038 |
| taker | KLAX | 3442 | 0.387 | -123.650 | -0.036 |
| taker | KMDW | 2880 | 0.398 | -72.640 | -0.025 |
| taker | KMIA | 2202 | 0.436 | -9.630 | -0.004 |
| taker | KNYC | 2727 | 0.404 | -13.450 | -0.005 |
| taker | KSDF | 327 | 0.278 | -8.160 | -0.025 |

By side:

| variant | side | trades | win rate | P&L ($) | P&L per trade ($) |
|---|---|---|---|---|---|
| maker | no | 6490 | 0.651 | 79.940 | 0.012 |
| maker | yes | 3467 | 0.140 | -7.350 | -0.002 |
| taker | no | 6588 | 0.604 | -168.680 | -0.026 |
| taker | yes | 4990 | 0.131 | -58.850 | -0.012 |

By price bucket:

| variant | price_bucket | trades | win rate | P&L ($) | P&L per trade ($) |
|---|---|---|---|---|---|
| maker | 10-30¢ | 1477 | 0.188 | -5.090 | -0.003 |
| maker | 30-70¢ | 4507 | 0.550 | 1.380 | 0.000 |
| maker | 70-90¢ | 1847 | 0.845 | 87.280 | 0.047 |
| maker | <10¢ | 1783 | 0.038 | -23.020 | -0.013 |
| maker | >90¢ | 343 | 0.959 | 12.040 | 0.035 |
| taker | 10-30¢ | 1946 | 0.181 | -24.200 | -0.012 |
| taker | 30-70¢ | 5017 | 0.529 | -157.230 | -0.031 |
| taker | 70-90¢ | 1795 | 0.820 | 15.820 | 0.009 |
| taker | <10¢ | 2793 | 0.045 | -60.060 | -0.022 |
| taker | >90¢ | 27 | 0.852 | -1.860 | -0.069 |

By month:

| variant | month | trades | win rate | P&L ($) | P&L per trade ($) |
|---|---|---|---|---|---|
| maker | 2025-02 | 501 | 0.531 | 22.400 | 0.045 |
| maker | 2025-03 | 611 | 0.493 | -0.630 | -0.001 |
| maker | 2025-04 | 579 | 0.522 | 13.310 | 0.023 |
| maker | 2025-05 | 592 | 0.498 | -0.570 | -0.001 |
| maker | 2025-06 | 651 | 0.508 | 8.550 | 0.013 |
| maker | 2025-07 | 701 | 0.471 | -8.050 | -0.011 |
| maker | 2025-08 | 751 | 0.454 | 8.810 | 0.012 |
| maker | 2025-09 | 654 | 0.492 | 13.010 | 0.020 |
| maker | 2025-10 | 603 | 0.512 | 22.380 | 0.037 |
| maker | 2025-11 | 369 | 0.455 | -1.640 | -0.004 |
| maker | 2025-12 | 305 | 0.475 | 5.730 | 0.019 |
| maker | 2026-01 | 331 | 0.544 | 14.340 | 0.043 |
| maker | 2026-02 | 240 | 0.487 | -0.120 | -0.001 |
| maker | 2026-03 | 394 | 0.574 | 7.960 | 0.020 |
| maker | 2026-04 | 368 | 0.462 | -14.000 | -0.038 |
| maker | 2026-05 | 397 | 0.421 | -10.660 | -0.027 |
| maker | 2026-06 | 343 | 0.405 | -0.720 | -0.002 |
| maker | 2026-07 | 373 | 0.440 | 7.860 | 0.021 |
| maker | 2026-08 | 280 | 0.404 | -0.930 | -0.003 |
| maker | 2026-09 | 300 | 0.410 | 2.200 | 0.007 |
| maker | 2026-10 | 360 | 0.336 | -9.780 | -0.027 |
| maker | 2026-11 | 254 | 0.327 | -6.860 | -0.027 |
| taker | 2025-02 | 214 | 0.509 | 7.810 | 0.036 |
| taker | 2025-03 | 334 | 0.473 | -2.600 | -0.008 |
| taker | 2025-04 | 367 | 0.480 | 0.960 | 0.003 |
| taker | 2025-05 | 371 | 0.485 | -1.350 | -0.004 |
| taker | 2025-06 | 522 | 0.410 | -36.310 | -0.070 |
| taker | 2025-07 | 426 | 0.437 | -22.630 | -0.053 |
| taker | 2025-08 | 546 | 0.430 | -2.390 | -0.004 |
| taker | 2025-09 | 531 | 0.450 | -3.350 | -0.006 |
| taker | 2025-10 | 491 | 0.450 | -0.810 | -0.002 |
| taker | 2025-11 | 326 | 0.439 | 5.850 | 0.018 |
| taker | 2025-12 | 399 | 0.434 | 4.510 | 0.011 |
| taker | 2026-01 | 409 | 0.472 | 6.770 | 0.017 |
| taker | 2026-02 | 445 | 0.380 | -25.450 | -0.057 |
| taker | 2026-03 | 686 | 0.506 | 2.140 | 0.003 |
| taker | 2026-04 | 851 | 0.411 | -28.410 | -0.033 |
| taker | 2026-05 | 655 | 0.344 | -25.880 | -0.040 |
| taker | 2026-06 | 646 | 0.339 | -11.730 | -0.018 |
| taker | 2026-07 | 651 | 0.379 | -5.650 | -0.009 |
| taker | 2026-08 | 633 | 0.324 | -11.170 | -0.018 |
| taker | 2026-09 | 669 | 0.365 | -14.970 | -0.022 |
| taker | 2026-10 | 850 | 0.286 | -44.520 | -0.052 |
| taker | 2026-11 | 556 | 0.277 | -18.350 | -0.033 |

## Settings

```
blend_weight_model: 0.5
halflife_days: 10.0
holdout_start: 2026-08-01
lags: {'gfs_seamless': 5.0, 'ecmwf_ifs025': 8.0, 'icon_seamless': 5.0, 'gem_seamless': 6.0, 'ncep_nbm_conus': 2.0}
min_edge: 0.03
min_training_days: 365
models: ['gfs_seamless', 'ecmwf_ifs025', 'icon_seamless', 'gem_seamless']
refit: monthly
sigma_floor_f: 1.0
sizing: flat 1 contract
```
