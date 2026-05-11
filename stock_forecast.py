"""Stock price trend forecasting with AR, MA, and ARIMA models.

This project downloads 5 years of Yahoo Finance data, checks stationarity with
ADF, compares AR/MA/ARIMA forecasts, and reports RMSE.

Default ticker: AAPL
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, Tuple
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend — no Tk needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")

TICKER = "AAPL"
PERIOD = "5y"
TRAIN_RATIO = 0.8
MAX_AR_ORDER = 5
MAX_MA_ORDER = 5
MAX_ARIMA_P = 3
MAX_ARIMA_Q = 3
OUTPUT_DIR = Path("outputs")


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR


def download_data(ticker: str, period: str) -> pd.DataFrame:
    data = yf.download(ticker, period=period, auto_adjust=False, progress=False)
    if data.empty:
        raise ValueError(f"No data returned for {ticker}. Check the ticker symbol or network access.")
    if "Close" not in data.columns:
        raise ValueError("The downloaded dataset does not contain a Close column.")

    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    data = pd.DataFrame({"Close": close}).dropna().copy()
    data.index = pd.to_datetime(data.index)
    data.sort_index(inplace=True)
    return data


def run_adf_test(series: pd.Series, label: str) -> Dict[str, float | str]:
    statistic, p_value, used_lag, n_obs, critical_values, icbest = adfuller(series.dropna())
    print(f"\nADF test for {label}")
    print("-" * (15 + len(label)))
    print(f"ADF Statistic: {statistic:.6f}")
    print(f"p-value:       {p_value:.6f}")
    print(f"Used lags:     {used_lag}")
    print(f"Observations:  {n_obs}")
    for key, value in critical_values.items():
        print(f"Critical value ({key}): {value:.6f}")

    interpretation = (
        "Stationary (reject the null hypothesis of a unit root)"
        if p_value < 0.05
        else "Not stationary (fail to reject the null hypothesis of a unit root)"
    )
    print(f"Interpretation: {interpretation}")
    return {
        "label": label,
        "adf_statistic": statistic,
        "p_value": p_value,
        "used_lag": used_lag,
        "n_obs": n_obs,
        "interpretation": interpretation,
    }


def print_section(title: str) -> None:
    print(f"\n{title}")
    print("=" * len(title))


def print_historical_summary(data: pd.DataFrame) -> None:
    close = data["Close"]
    returns = close.pct_change().dropna()

    print_section("Historical Stock Analysis")
    print(f"Ticker: {TICKER}")
    print(f"Period: {PERIOD}")
    print(f"Observation count: {len(close)}")
    print(f"Start date: {close.index.min().date()}")
    print(f"End date:   {close.index.max().date()}")
    print(f"First close: {close.iloc[0]:.2f}")
    print(f"Last close:  {close.iloc[-1]:.2f}")
    print(f"Minimum close: {close.min():.2f}")
    print(f"Maximum close: {close.max():.2f}")
    print(f"Average close: {close.mean():.2f}")
    print(f"Daily return mean: {returns.mean() * 100:.3f}%")
    print(f"Daily return volatility: {returns.std() * 100:.3f}%")


def plot_price_history(data: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(data.index, data["Close"], color="#0f766e", linewidth=2)
    ax.set_title(f"{TICKER} Closing Price Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing Price (USD)")
    ax.set_xlim(data.index.min(), data.index.max())
    fig.tight_layout()
    fig.savefig(out_dir / "price_history.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_stationarity_helpers(data: pd.DataFrame, out_dir: Path) -> None:
    rolling_mean = data["Close"].rolling(window=30).mean()
    rolling_std = data["Close"].rolling(window=30).std()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(data.index, data["Close"], color="#1d4ed8", label="Close", linewidth=1.8)
    ax.plot(data.index, rolling_mean, color="#dc2626", label="30-day rolling mean", linewidth=2)
    ax.plot(data.index, rolling_std, color="#7c3aed", label="30-day rolling std", linewidth=2)
    ax.set_title(f"{TICKER} Close Price with Rolling Mean and Standard Deviation")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price / Volatility")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "rolling_stats.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def train_test_split_time_series(data: pd.DataFrame, train_ratio: float) -> Tuple[pd.Series, pd.Series]:
    split_point = int(len(data) * train_ratio)
    train = data["Close"].iloc[:split_point]
    test = data["Close"].iloc[split_point:]
    return train, test


def fit_best_model(train: pd.Series, order_candidates: Iterable[Tuple[int, int, int]], model_name: str):
    best_result = None
    best_order = None
    best_aic = np.inf

    for order in order_candidates:
        try:
            fitted = ARIMA(train, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
            if fitted.aic < best_aic:
                best_aic = fitted.aic
                best_result = fitted
                best_order = order
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError(f"Could not fit any {model_name} model candidate.")

    return best_result, best_order, best_aic


def make_forecast(result, steps: int, test_index: pd.Index) -> pd.Series:
    forecast = result.forecast(steps=steps)
    forecast = pd.Series(np.asarray(forecast), index=test_index, name="Forecast")
    return forecast


def evaluate_forecast(actual: pd.Series, predicted: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def evaluate_mae(actual: pd.Series, predicted: pd.Series) -> float:
    return float(mean_absolute_error(actual, predicted))


def forecast_trend_description(forecast: pd.Series, reference_value: float) -> str:
    end = float(forecast.iloc[-1])
    direction = "upward" if end > reference_value else "downward" if end < reference_value else "flat"
    change = ((end - reference_value) / reference_value) * 100 if reference_value else 0.0
    return f"{direction} trend from {reference_value:.2f} to {end:.2f} ({change:.2f}% change)"


def print_forecast_preview(name: str, forecast: pd.Series, reference_value: float) -> None:
    print(f"{name} forecast")
    print("-" * (len(name) + 9))
    print(f"Next predicted values: {', '.join(f'{value:.2f}' for value in forecast.head(5))}")
    print(f"Trend view: {forecast_trend_description(forecast, reference_value)}")


def plot_forecasts(train: pd.Series, test: pd.Series, forecasts: Dict[str, pd.Series], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.plot(train.index, train, label="Train", color="#64748b", linewidth=1.6)
    ax.plot(test.index, test, label="Actual", color="#0f172a", linewidth=2.4)

    colors = {
        "AR": "#2563eb",
        "MA": "#16a34a",
        "ARIMA": "#dc2626",
    }
    for name, forecast in forecasts.items():
        ax.plot(forecast.index, forecast, label=f"{name} Forecast", color=colors[name], linewidth=2)

    ax.set_title(f"{TICKER} Forecast Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing Price (USD)")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_summary_table(results: pd.DataFrame) -> None:
    print_section("Comparison of Models")
    print(
        results.to_string(
            index=False,
            formatters={
                "RMSE": "{:.4f}".format,
                "MAE": "{:.4f}".format,
                "AIC": "{:.2f}".format,
            },
        )
    )


def main() -> None:
    out_dir = ensure_output_dir()

    print(f"Downloading {PERIOD} of historical data for {TICKER}...")
    data = download_data(TICKER, PERIOD)
    print(f"Rows downloaded: {len(data)}")

    print_historical_summary(data)
    plot_price_history(data, out_dir)
    plot_stationarity_helpers(data, out_dir)

    raw_adf = run_adf_test(data["Close"], "raw closing prices")
    differenced_adf = run_adf_test(data["Close"].diff().dropna(), "first-differenced closing prices")

    train, test = train_test_split_time_series(data, TRAIN_RATIO)
    print(f"\nTrain size: {len(train)}")
    print(f"Test size:  {len(test)}")

    ar_result, ar_order, ar_aic = fit_best_model(
        train,
        ((p, 0, 0) for p in range(1, MAX_AR_ORDER + 1)),
        "AR",
    )
    ma_result, ma_order, ma_aic = fit_best_model(
        train,
        ((0, 0, q) for q in range(1, MAX_MA_ORDER + 1)),
        "MA",
    )
    arima_result, arima_order, arima_aic = fit_best_model(
        train,
        ((p, 1, q) for p in range(1, MAX_ARIMA_P + 1) for q in range(1, MAX_ARIMA_Q + 1)),
        "ARIMA",
    )

    forecasts = {
        "AR": make_forecast(ar_result, len(test), test.index),
        "MA": make_forecast(ma_result, len(test), test.index),
        "ARIMA": make_forecast(arima_result, len(test), test.index),
    }

    print_section("AR / MA / ARIMA Predictions")
    print(f"Best AR order: {ar_order} | AIC: {ar_aic:.2f}")
    print(f"Best MA order: {ma_order} | AIC: {ma_aic:.2f}")
    print(f"Best ARIMA order: {arima_order} | AIC: {arima_aic:.2f}")
    for name, forecast in forecasts.items():
        print_forecast_preview(name, forecast, float(test.iloc[0]))

    scores = []
    for name, forecast in forecasts.items():
        rmse = evaluate_forecast(test, forecast)
        mae = evaluate_mae(test, forecast)
        scores.append(
            {
                "Model": name,
                "Order": {
                    "AR": ar_order,
                    "MA": ma_order,
                    "ARIMA": arima_order,
                }[name],
                "AIC": {
                    "AR": ar_aic,
                    "MA": ma_aic,
                    "ARIMA": arima_aic,
                }[name],
                "RMSE": rmse,
                "MAE": mae,
            }
        )

    results = pd.DataFrame(scores).sort_values("RMSE").reset_index(drop=True)
    print_summary_table(results)

    plot_forecasts(train, test, forecasts, out_dir)

    winner = results.iloc[0]
    print_section("Forecasted Stock Trend")
    print(f"Latest observed close: {float(test.iloc[0]):.2f}")
    print(f"AR trend: {forecast_trend_description(forecasts['AR'], float(test.iloc[0]))}")
    print(f"MA trend: {forecast_trend_description(forecasts['MA'], float(test.iloc[0]))}")
    print(f"ARIMA trend: {forecast_trend_description(forecasts['ARIMA'], float(test.iloc[0]))}")

    print_section("Final Conclusion")
    print(
        f"The best-performing model on this dataset is {winner['Model']} with order {winner['Order']} "
        f"and RMSE {winner['RMSE']:.4f} and MAE {winner['MAE']:.4f}."
    )
    print(
        "Stock prices are noisy and non-stationary, so even the best time series model should be "
        "treated as a short-horizon trend estimate rather than a guaranteed prediction."
    )
    print_section("Stationarity Checking (ADF Test)")
    print(f"Raw prices p-value: {raw_adf['p_value']:.6f}")
    print(f"First-differenced prices p-value: {differenced_adf['p_value']:.6f}")
    print(
        "If the first-differenced p-value is lower than the raw-price p-value, the series is closer to stationary."
    )


if __name__ == "__main__":
    main()
