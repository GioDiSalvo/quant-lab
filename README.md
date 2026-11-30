# Quant Lab

A small, tested Python framework for systematic-trading research, built from scratch to answer one question properly: **when a backtest looks good, how do you know it is not noise?**

The pipeline goes from raw candles to a performance table — data download and validation, feature engineering, signal generation, transaction costs, backtesting, portfolio blending, risk analysis — and every statistic it produces comes with its uncertainty. The worked example is BTC/USDT daily data from Binance (1,000 bars, 2024-02-20 to 2026-11-15). The conclusions are printed from the numbers rather than written by hand, so the text in the notebooks always matches the data on disk.

The headline result is a negative one, reported as such: on 2.7 years of daily data the standard error of an annualized Sharpe ratio is about 0.6, and **no strategy in the study — including buy-and-hold — has a Sharpe ratio distinguishable from zero.**

## Layout

```
src/quantlab/
  data/binance.py               download a fixed window of candles, clean it, validate it, parquet I/O
  features/technical_features.py returns, log returns, rolling volatility, moving averages, momentum
  backtest/strategy.py          sign signal with threshold, lagged positions, gross and net returns
  backtest/metrics.py           equity curve, drawdown, CAGR, volatility, Sharpe and its standard error, VaR, ES
  backtest/report.py            performance table, formatting, plain-language verdict on a Sharpe ratio
  portfolio/allocation.py       weighted blend of strategy returns
  utils/stats.py                autocorrelations, noise band, Ljung-Box (standard and heteroskedasticity-robust)
notebooks/
  01_download_binance.ipynb     fixed-window download, saved to data/raw/ (not committed)
  02_exploratory_data_analysis.ipynb
  03_feature_engineering.ipynb  predictive correlations, stationarity, autocorrelation tests
  04_first_strategy.ipynb       momentum and moving-average rules, costs, thresholds, out-of-sample check
  05_portfolio_construction.ipynb equal-weight blend of the two rules
  06_risk_analysis.ipynb        rolling volatility, VaR, expected shortfall, drawdowns, precision of a Sharpe ratio
tests/test_quantlab.py          pytest suite (see below)
```

## Design choices

- **Reproducible data.** `download_binance_klines` takes a fixed UTC window, so every run returns the same 1,000 bars. Before returning, it asserts that every candle is closed, that timestamps are unique, increasing and equally spaced (no missing day), that there are no NaNs, and that `low <= open, close <= high` on every bar. Bad data raises instead of flowing downstream.
- **No look-ahead.** The position held on day *t* is the signal known at the close of day *t−1* (`positions = signal.shift(1)`). Where a rolling feature is still undefined (warm-up), the signal is 0: no position is taken on information that does not exist yet.
- **Costs per unit of turnover.** `net_returns` charges a proportional cost (10 bp in the notebooks) on `|Δposition|`, so flipping from +1 to −1 pays twice.
- **Every Sharpe ratio with its standard error.** `sharpe_se` implements Lo (2002) for i.i.d. returns: annualized, the standard error is roughly `1 / sqrt(years)`. `sharpe_verdict` turns the pair into words: *indistinguishable from zero* unless |Sharpe| ≥ 2 s.e. Annualization uses 365 days (Bitcoin trades every day) and a zero risk-free rate, stated explicitly.
- **Dependence tests that keep their size.** The standard Ljung-Box test over-rejects when volatility clusters. `ljung_box(..., robust=True)` divides each squared autocorrelation by `1 + γ_{r²}(k)/σ⁴` (Diebold 1986; Lobato, Nankervis and Savin 2001); the test suite checks on simulated GARCH series that the standard test rejects far too often and the robust one stays near 5%.
- **Stationarity by permutation.** Whether the rolling mean and variance move "a lot" is judged against shuffled returns, which keep the distribution and destroy the time structure.
- **Parameters chosen in-sample are checked out-of-sample.** The signal threshold is picked on the first 60% of the data and evaluated on the last 40%.

## Minimal example

```python
from quantlab.data.binance import load_parquet
from quantlab.features.technical_features import add_returns, add_momentum
from quantlab.backtest.strategy import sign_signal, net_returns
from quantlab.backtest.report import performance_table, format_table

df = add_momentum(add_returns(load_parquet('data/raw/BTCUSDT_1d.parquet')), 20)
signal = sign_signal(df['momentum_20'], threshold=0.02)   # +1 long, -1 short, 0 while the feature is undefined
net = net_returns(signal, df['returns'], cost=0.001)       # position_t = signal_{t-1}; 10 bp per unit traded
print(format_table(performance_table({'momentum_20d': net, 'buy_and_hold': df['returns']})))
```

## What the study finds

Data: BTC/USDT, daily, 2024-02-20 → 2026-11-15 (1,000 bars, Binance spot API). Rules: 20-day momentum (sign of the 20-day return) and price vs 20-day moving average, long/short, 10 bp per unit traded. Numbers below are those printed by the notebooks; re-running regenerates them.

**Features (notebook 03).** The correlation between 20-day momentum and the next-day return is −0.029, and between the distance from the 50-day average and the next-day return +0.007; both sit inside the ±2/√n noise band (≈ ±0.065). The 30-day mean moves as much as in shuffled data (permutation p = 0.65); the 30-day variance changes by a factor of 16, far more than in shuffled data (p = 0.02): returns are not stationary in variance. Autocorrelation of returns is not significant once volatility clustering is accounted for (robust Ljung-Box p = 0.27; standard test p = 0.10); autocorrelation of |returns| is strongly significant (p ≈ 3·10⁻¹⁰).

**Strategies (notebook 04), full sample:**

| strategy                        | CAGR   | ann. vol | Sharpe ± s.e. | max drawdown |
|---------------------------------|-------:|---------:|--------------:|-------------:|
| buy-and-hold                    |  +8.5% |    47.0% |  +0.41 ± 0.60 |       −53.0% |
| momentum 20d, gross             | −10.9% |    45.7% |  −0.02 ± 0.60 |       −58.3% |
| momentum 20d, net               | −18.0% |    45.8% |  −0.21 ± 0.60 |       −65.6% |
| price vs SMA 20, gross          |  −0.9% |    45.8% |  +0.21 ± 0.60 |       −50.6% |
| price vs SMA 20, net            |  −8.4% |    45.9% |  +0.04 ± 0.60 |       −54.6% |
| equal-weight blend of the two   | −11.9% |    41.9% |  −0.09 ± 0.60 |       −55.9% |

Costs take about 7% per year from each rule. With a threshold chosen in-sample (first 60% of the data) the out-of-sample Sharpe ratios are +0.62 ± 0.96 and +0.73 ± 0.96: with a standard error close to 1 on the out-of-sample period, these numbers cannot show that the threshold captures anything real.

**Portfolio (notebook 05).** The two rules trade the same asset on similar information (daily-return correlation 0.68), so the equal-weight blend diversifies little: 42% volatility against 46% for each rule. This is a blend of two signals on one asset, not a portfolio.

**Risk (notebook 06).** Tail risk is nearly identical across strategies (VaR₉₅ 3.5–3.8%, expected shortfall 5.2–5.5%) because they all hold the same asset at the same size; the daily loss distribution is driven by the asset, not the rule. Drawdowns do differ, because they depend on the path of positions.

**Bottom line.** The sample is too short to rank any of these rules against buy-and-hold, and the study says so. A Sharpe ratio must exceed roughly 1.2 in absolute value to clear two standard errors on 2.7 years of daily data.

## Getting started

```bash
git clone https://github.com/GioDiSalvo/quant-lab.git
cd quant-lab
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in order from the `notebooks/` folder; `01_download_binance.ipynb` fetches the data into `data/raw/` (parquet files are git-ignored, so this step is required once). The notebooks add `../src` to `sys.path`; the tests do the same through `tests/conftest.py`, so from the project root:

```bash
pytest
```

## Tests

The suite exercises the parts of a backtest that silently go wrong:

- signals are 0 wherever the feature is undefined, and the threshold is symmetric around zero;
- the position is the previous day's signal, and a return earned on the day a signal turns on is never counted (no look-ahead);
- costs are proportional to the size of the trade, and nothing is charged without trading;
- metrics on hand-computed cases (total return, drawdown, CAGR, NaN handling, VaR and ES as positive losses);
- the Sharpe standard error matches `1/sqrt(years)` and, by simulation, the actual dispersion of Sharpe estimates;
- the Ljung-Box test rejects ~5% of i.i.d. series, detects an AR(1), and its robust version keeps its size under GARCH-type volatility clustering;
- feature warm-up lengths are exactly as expected;
- the data cleaner refuses an open candle, a missing day and an inconsistent bar.

## Limitations and next steps

- One asset, 2.7 years: the statistical power is the binding constraint, and the study stops where the data stop. The natural continuation is cross-sectional breadth (many assets, one rule), which raises power far faster than waiting for more history.
- The Sharpe standard error assumes i.i.d. returns; a block bootstrap would respect volatility clustering.
- Positions are ±1 units: volatility targeting would make the rules comparable on risk.
- The blend in notebook 05 is a demonstration; a real allocation needs several assets or low-correlation signals and weights from an estimated covariance.
- Packaging: the package is imported through `sys.path` today; a `pyproject.toml` with `pip install -e .` is the next housekeeping step.

## References

- Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal*, 58(4).
- Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2).
- Diebold, F. X. (1986). Testing for serial correlation in the presence of ARCH. *Proceedings of the Business and Economic Statistics Section, American Statistical Association*.
- Lobato, I., Nankervis, J. C. and Savin, N. E. (2001). Testing for autocorrelation using a modified Box-Pierce Q test. *International Economic Review*, 42(1).
