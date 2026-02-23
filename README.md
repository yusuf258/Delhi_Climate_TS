# Delhi Climate Forecasting | Time Series Analysis

Multi-model time series forecasting pipeline for Delhi's daily climate data, comparing Prophet, Random Forest with lag features, and LSTM.

## Problem Statement
Forecast Delhi's **mean temperature** using historical climate records. The project evaluates classical statistical models, tree-based ML, and deep learning approaches on the same time series.

## Dataset
| Attribute | Detail |
|---|---|
| File | `DailyDelhiClimateTrain.csv` / `DailyDelhiClimateTest.csv` |
| Records | 1,462 daily observations (2013–2017) |
| Features | meantemp, humidity, wind_speed, meanpressure |
| Target | `meantemp` (daily mean temperature in °C) |

## Methodology
1. **EDA & Visualization** — Time series plots, seasonal decomposition, rolling statistics
2. **Stationarity Test** — ADF (Augmented Dickey-Fuller) test
3. **Model 1 — Prophet** — Facebook's additive forecasting model with trend + seasonality
4. **Model 2 — Random Forest** — Lag features engineering (t-1, t-7, t-30) for supervised learning
5. **Model 3 — LSTM** — Sequential RNN with sliding window approach
6. **Evaluation** — MAE, RMSE, MAPE comparison across models

## Results
Three models compared: Prophet (interpretable seasonality), Random Forest with lag features, and LSTM (deep learning sequence model).

## Technologies
`Python` · `Prophet` · `scikit-learn` · `TensorFlow/Keras` · `Pandas` · `NumPy` · `Matplotlib` · `statsmodels` · `joblib`

## File Structure
```
05_Delhi_Climate_TS/
├── project_notebook.ipynb          # Main notebook
├── DailyDelhiClimateTrain.csv      # Training data
├── DailyDelhiClimateTest.csv       # Test data
└── models/                         # Saved model files
```

## How to Run
```bash
cd 05_Delhi_Climate_TS
jupyter notebook project_notebook.ipynb
```
