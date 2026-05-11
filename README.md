# Stock Price Movement Prediction Using Time Series Models

This project forecasts stock price trends using historical Yahoo Finance data and compares three classical time series approaches:

- AR
- MA
- ARIMA

The default stock is `AAPL` and the analysis uses the last 5 years of daily data.

## What the project includes

- Historical closing price visualization
- Rolling mean and rolling standard deviation plot
- Augmented Dickey-Fuller test on raw prices and first differences
- Train/test split that respects time order
- Model comparison using AIC and RMSE
- Forecast graph with clean labels and titles
- Short conclusion and limitations

## Why the ADF test matters

The ADF test checks whether a time series has a unit root.

- If the p-value is below 0.05, you can reject the null hypothesis of a unit root and treat the series as stationary.
- If the p-value is above 0.05, the series is likely non-stationary.

Stock prices are usually non-stationary, so the test often supports differencing before fitting ARIMA-style models.

## How to run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the analysis:

```bash
python stock_forecast.py
```

The script will download Yahoo Finance data, print the ADF results, compare AR/MA/ARIMA models, and save plots into an `outputs` folder.

## Model comparison

The script searches small candidate grids for each model family and picks the best one by AIC:

- AR: `ARIMA(p, 0, 0)`
- MA: `ARIMA(0, 0, q)`
- ARIMA: `ARIMA(p, 1, q)`

It then evaluates each model on the test set using RMSE.

## Limitations

Stock prices are noisy, affected by news, macroeconomic events, and market sentiment, so classical time series models only capture historical pattern structure.

That means the forecast should be presented as a trend estimate, not a guaranteed future price.

## Suggested presentation points

If this is for class, mention:

- You used 5 years of data
- You compared multiple models instead of only one
- You interpreted the ADF results clearly
- You evaluated the models with RMSE
- You acknowledged the volatility limitation of stock markets
