# kalshi-weather-forecast

Course project (Prediction Market Challenge): a probability model for Kalshi's daily high-temperature markets
(`KXHIGH*`, 8 US cities), validated against the market price on past events.

## What it does

1. **Data**
   - Observed daily maximum: NWS Daily Climate Reports (CLI) for each settlement station, via the Iowa Environmental Mesonet.
   - Forecast: National Blend of Models station text product (NBS) — daytime max `txn` and its spread `xnd`.
   - Market: Kalshi public API — settled events and brackets (current and `/historical` endpoints), hourly candlesticks.
2. **Model**: per city, μ = a + b·(NBM forecast) by OLS; the error T − μ is modelled as a Normal with constant σ,
   a Normal with σ depending on NBM's spread, or a smoothed empirical (kernel) distribution. Bracket probability
   P(lo ≤ T ≤ hi) uses a ±0.5 °F continuity correction because CLI reports whole degrees.
3. **Validation**: expanding-window backtest by month (each month is predicted with earlier data only); Brier score and
   log loss against the Kalshi mid price at the same moment; calibration plots; a simulated betting rule using real
   bid/ask prices.
4. **Live table**: model probability vs current order book for open markets, quarter-Kelly stake capped at $200,
   expected P&L s·q/p − s.
5. **Bet log**: final bankroll and Brier score as defined by the course.

Two decision times are evaluated: `eve` (NBM 18/19Z run of the previous day, price at 23:00 UTC = 6 pm ET) and
`morn` (NBM 06/07Z run of the same day, price at 13:00 UTC = 8 am ET).

## Settlement stations

| City | Kalshi series | Station |
|---|---|---|
| New York | KXHIGHNY | KNYC (Central Park) |
| Chicago | KXHIGHCHI | KMDW (Midway) |
| Miami | KXHIGHMIA | KMIA |
| Austin | KXHIGHAUS | KAUS (Bergstrom) |
| Los Angeles | KXHIGHLAX | KLAX |
| Denver | KXHIGHDEN | KDEN |
| Philadelphia | KXHIGHPHIL | KPHL |
| Houston | KXHIGHTHOU | KHOU (Hobby) |

## Results so far (run on 18 Dec 2026)

Data: 5,736 city-days (Jan 2025 – 17 Dec 2026), 2,983 settled Kalshi events since Dec 2025. CLI and Kalshi settlement
values disagree on 0.2 % of days (Kalshi's value is used); bracket outcomes match Kalshi's `result` field 100 %.

Out-of-sample, on the 536 events with prices (11 Oct – 17 Dec 2026):

| Horizon | Model Brier (kernel) | Market Brier |
|---|---|---|
| eve | 0.122 | **0.091** |
| morn | 0.120 | **0.084** |

- The market is better: its implied mean temperature misses by ~1.5 °F (s.d.), NBM by ~2.3 °F.
- Blending the model into the market price makes the Brier score worse (w = 0.1 → 0.0921), so the model adds no
  information beyond the price.
- Betting on model–market disagreements lost about 11 % per dollar in the `eve` backtest while the model expected a
  large profit, i.e. its apparent edges are its own errors.
- Weak hypothesis under test: the favourite bracket is slightly under-priced in the morning (+6.9 % per dollar,
  s.e. 3.7 %), but the effect shrinks over time (December ≈ −2 %).

## How to run

Open `kalshi_weather_model.ipynb` in Google Colab and run all cells. The first run downloads the data (the Mesonet
and Kalshi rate-limit requests, so expect 20–60 minutes; archived winter prices are the slow part — set
`ARCHIVED_PRICE_MONTHS = ()` to skip them). Responses are cached on disk; set `USE_DRIVE = True` to keep the cache
in Google Drive.

`src/weather_model.py` is the same code as a plain module; `tests/test_offline.py` checks the parsers on real API
samples and runs the model, backtest and simulation on synthetic data without network access:

```
python tests/test_offline.py
```

## Files

```
kalshi_weather_model.ipynb   Colab notebook (main deliverable)
src/weather_model.py         same code as a module (cells marked with # %%)
tests/test_offline.py        offline test
tests/sample/                real API response samples used by the test
```
