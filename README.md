# SPY Direction Prediction

A machine learning pipeline that engineers features from SPY (S&P 500 ETF) price history and tests whether next-day price direction can be predicted — with a focus on rigorous, leakage-free validation rather than chasing a single good-looking number.

## What it does

1. Pulls historical daily OHLCV data for SPY using `yfinance`
2. Engineers features: lagged returns (1/5/10-day), moving averages (10/50-day), rolling volatility
3. Builds a leakage-free binary target (will tomorrow's close be higher than today's?)
4. Splits data chronologically (no shuffling — respects time order)
5. Trains and compares Logistic Regression and XGBoost classifiers
6. Validates results using 5-fold time-series cross-validation

## Results

An initial single train/test split produced ~52-53% accuracy — a promising-looking number.

Running proper time-series cross-validation told a different story: accuracy ranged from 44% to 62% across folds, averaging out close to (or below) a naive baseline of "always predict up." The initial result didn't hold up under more rigorous testing.

**Takeaway:** with these features, neither model found a stable, exploitable edge on next-day SPY direction — a legitimate finding, given how heavily arbitraged short-term price prediction is in real markets.

## Tech stack

Python · pandas · yfinance · scikit-learn · XGBoost · matplotlib

## Running it

```bash
python3 -m venv venv
source venv/bin/activate
pip install yfinance pandas numpy scikit-learn xgboost matplotlib
python3 data_pull.py
```
