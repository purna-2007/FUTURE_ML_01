"""Data preparation, feature engineering, forecasting, and business analytics
for the Superstore Sales & Demand Forecasting application (Future Interns Task 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "Sample - Superstore.csv"

REQUIRED_COLUMNS = {"Order Date", "Sales", "Region", "Category", "Segment"}
MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
WEEKDAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


@dataclass(frozen=True)
class DataCleaningReport:
    """Summary of data quality checks and cleaning steps performed on the CSV."""

    raw_rows: int
    cleaned_rows: int
    duplicate_rows: int
    invalid_date_rows: int
    invalid_sales_rows: int
    non_positive_sales_rows: int
    missing_detail_values: int
    encoding_used: str
    total_orders: int
    total_customers: int
    total_products: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    missing_by_column: pd.DataFrame


@dataclass(frozen=True)
class ForecastResult:
    """Holdout evaluation, future forecasts, and planning ranges across models."""

    selected_model: str
    holdout_months: int
    validation_actual: pd.Series
    validation_forecast: pd.Series
    forecast: pd.Series
    error_band: float
    evaluation: pd.DataFrame
    feature_preview: pd.DataFrame
    all_validation_forecasts: dict[str, pd.Series] = field(default_factory=dict)
    all_future_forecasts: dict[str, pd.Series] = field(default_factory=dict)
    all_error_bands: dict[str, float] = field(default_factory=dict)


def _read_csv_with_fallback(source: str | Path | BinaryIO | BytesIO) -> tuple[pd.DataFrame, str]:
    """Read a CSV file trying common retail-dataset encodings."""
    encodings = ("cp1252", "utf-8-sig", "utf-8", "latin1")
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            frame = pd.read_csv(source, encoding=encoding)
            return frame, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode CSV with supported encodings: {last_error}")


def load_orders_with_report(
    source: str | Path | BinaryIO | BytesIO,
) -> tuple[pd.DataFrame, DataCleaningReport]:
    """Load, validate, and clean the Superstore orders dataset."""
    if isinstance(source, (str, Path)) and not Path(source).is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")

    raw_df, encoding_used = _read_csv_with_fallback(source)
    raw_df.columns = [str(col).strip() for col in raw_df.columns]

    missing_cols = sorted(REQUIRED_COLUMNS - set(raw_df.columns))
    if missing_cols:
        raise ValueError(
            "Dataset is missing required column(s): " + ", ".join(missing_cols)
        )

    raw_rows = len(raw_df)
    missing_summary = (
        raw_df.isna()
        .sum()
        .rename_axis("Column")
        .reset_index(name="Missing values")
    )
    missing_summary["Missing (%)"] = (
        missing_summary["Missing values"] / max(raw_rows, 1) * 100.0
    ).round(2)

    df = raw_df.copy()
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        df = df.drop_duplicates().copy()

    # Clean dates and target sales column
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    invalid_date_rows = int(df["Order Date"].isna().sum())

    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    invalid_sales_rows = int(df["Sales"].isna().sum())
    valid_mask = df["Order Date"].notna() & df["Sales"].notna()
    df = df.loc[valid_mask].copy()

    non_positive_sales_rows = int((df["Sales"] <= 0).sum())
    if non_positive_sales_rows:
        df = df.loc[df["Sales"] > 0].copy()

    # Ensure optional business columns exist with clean defaults
    missing_detail_values = 0
    for numeric_col, default_val in (
        ("Quantity", 0.0),
        ("Profit", 0.0),
        ("Discount", 0.0),
    ):
        if numeric_col in df.columns:
            coerced = pd.to_numeric(df[numeric_col], errors="coerce")
            missing_detail_values += int(coerced.isna().sum())
            df[numeric_col] = coerced.fillna(default_val)
        else:
            df[numeric_col] = default_val

    if "Sub-Category" not in df.columns:
        df["Sub-Category"] = "Unspecified"
    if "Order ID" not in df.columns:
        df["Order ID"] = [f"ORD-{i:06d}" for i in range(1, len(df) + 1)]
    if "Customer ID" not in df.columns:
        df["Customer ID"] = "Unknown"
    if "Product Name" not in df.columns:
        df["Product Name"] = "Unknown"
    if "Ship Mode" not in df.columns:
        df["Ship Mode"] = "Standard"
    if "State" not in df.columns:
        df["State"] = "Unknown"
    if "City" not in df.columns:
        df["City"] = "Unknown"

    if "Ship Date" in df.columns:
        df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
        df["Ship days"] = (df["Ship Date"] - df["Order Date"]).dt.days.clip(lower=0)
    else:
        df["Ship days"] = np.nan

    for text_col in ("Region", "Category", "Sub-Category", "Segment", "State", "City", "Ship Mode"):
        df[text_col] = df[text_col].astype(str).str.strip().replace({"nan": "Unspecified", "": "Unspecified"})

    # Time-based order features
    df["Order Year"] = df["Order Date"].dt.year
    df["Order Month"] = df["Order Date"].dt.month
    df["Order Quarter"] = df["Order Date"].dt.quarter
    df["Order Weekday"] = df["Order Date"].dt.dayofweek
    df["Order Month Name"] = df["Order Date"].dt.strftime("%b")
    df["Year-Quarter"] = (
        df["Order Year"].astype(str) + " Q" + df["Order Quarter"].astype(str)
    )

    if df.empty:
        raise ValueError("No valid order rows remain after cleaning dates and sales.")

    df = df.sort_values("Order Date").reset_index(drop=True)

    report = DataCleaningReport(
        raw_rows=raw_rows,
        cleaned_rows=len(df),
        duplicate_rows=duplicate_rows,
        invalid_date_rows=invalid_date_rows,
        invalid_sales_rows=invalid_sales_rows,
        non_positive_sales_rows=non_positive_sales_rows,
        missing_detail_values=missing_detail_values,
        encoding_used=encoding_used,
        total_orders=int(df["Order ID"].nunique()),
        total_customers=int(df["Customer ID"].nunique()),
        total_products=int(df["Product Name"].nunique()),
        date_min=df["Order Date"].min(),
        date_max=df["Order Date"].max(),
        missing_by_column=missing_summary,
    )
    return df, report


def load_orders(dataset_path: str | Path) -> tuple[pd.DataFrame, int, int, int]:
    """Backward-compatible loader returning (orders, raw_rows, invalid_rows, missing_detail_values)."""
    df, report = load_orders_with_report(dataset_path)
    invalid_rows = report.raw_rows - report.cleaned_rows
    return df, report.raw_rows, invalid_rows, report.missing_detail_values


def aggregate_monthly_sales(
    orders: pd.DataFrame,
    *,
    region: str = "All",
    category: str = "All",
    segment: str = "All",
    sub_category: str = "All",
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Filter orders and aggregate monthly sales on a continuous calendar index."""
    filtered = orders
    if region != "All":
        filtered = filtered.loc[filtered["Region"] == region]
    if category != "All":
        filtered = filtered.loc[filtered["Category"] == category]
    if segment != "All":
        filtered = filtered.loc[filtered["Segment"] == segment]
    if sub_category != "All" and "Sub-Category" in filtered.columns:
        filtered = filtered.loc[filtered["Sub-Category"] == sub_category]

    if filtered.empty:
        raise ValueError(
            "No orders match this combination of filters. Try widening one or more selections."
        )

    monthly_raw = (
        filtered.assign(_month=filtered["Order Date"].dt.to_period("M").dt.to_timestamp())
        .groupby("_month")["Sales"]
        .sum()
        .sort_index()
    )

    full_calendar = pd.date_range(monthly_raw.index.min(), monthly_raw.index.max(), freq="MS")
    monthly_sales = monthly_raw.reindex(full_calendar, fill_value=0.0).astype(float)
    monthly_sales.index.name = "Month"
    missing_months = int(full_calendar.difference(monthly_raw.index).size)

    if len(monthly_sales) < 24:
        raise ValueError(
            f"Only {len(monthly_sales)} month(s) of history match this selection. "
            "At least 24 months are needed to run a reliable seasonal forecast and holdout check."
        )

    return filtered.copy(), monthly_sales, missing_months


def engineer_monthly_features(monthly_sales: pd.Series) -> pd.DataFrame:
    """Create interpretable time-based features for analysis and ML modeling."""
    df = pd.DataFrame({"Sales": monthly_sales.astype(float)}, index=monthly_sales.index)
    df.index.name = "Month"
    df["Trend index"] = np.arange(len(df), dtype=int)
    df["Year"] = df.index.year
    df["Month #"] = df.index.month
    df["Month name"] = df.index.strftime("%b")
    df["Quarter"] = df.index.quarter
    df["Season sin (12m)"] = np.sin(2.0 * np.pi * df["Month #"] / 12.0).round(3)
    df["Season cos (12m)"] = np.cos(2.0 * np.pi * df["Month #"] / 12.0).round(3)
    df["Lag 1m ($)"] = df["Sales"].shift(1)
    df["Lag 3m ($)"] = df["Sales"].shift(3)
    df["Lag 12m ($)"] = df["Sales"].shift(12)
    df["Rolling 3m avg ($)"] = df["Sales"].shift(1).rolling(3, min_periods=1).mean()
    df["Rolling 6m avg ($)"] = df["Sales"].shift(1).rolling(6, min_periods=1).mean()
    df["Q4 peak flag"] = (df["Quarter"] == 4).astype(int)
    return df.reset_index()


def _time_season_features(t_indices: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Deterministic time trend + harmonic seasonality matrix (no leakage)."""
    return np.column_stack(
        [
            t_indices.astype(float),
            np.sin(2.0 * np.pi * months / 12.0),
            np.cos(2.0 * np.pi * months / 12.0),
            np.sin(4.0 * np.pi * months / 12.0),
            np.cos(4.0 * np.pi * months / 12.0),
        ]
    )


def _forecast_seasonal_naive(train: pd.Series, horizon: int) -> pd.Series:
    """Repeat the same calendar month values from the latest 12-month cycle."""
    last_year = train.iloc[-12:].to_numpy(dtype=float)
    preds = np.resize(last_year, horizon)
    future_index = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    return pd.Series(np.clip(preds, 0.0, None), index=future_index)


def _forecast_ridge(train: pd.Series, horizon: int) -> pd.Series:
    """Ridge regression on linear trend and harmonic monthly seasonality."""
    n = len(train)
    t_train = np.arange(n)
    m_train = train.index.month.to_numpy()
    x_train = _time_season_features(t_train, m_train)

    model = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    model.fit(x_train, train.to_numpy(dtype=float))

    future_index = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    t_future = np.arange(n, n + horizon)
    m_future = future_index.month.to_numpy()
    x_future = _time_season_features(t_future, m_future)

    preds = np.clip(model.predict(x_future), 0.0, None)
    return pd.Series(preds, index=future_index)


def _forecast_trend_seasonal_index(train: pd.Series, horizon: int) -> pd.Series:
    """Linear trend multiplied by historical monthly seasonal factors."""
    values = train.to_numpy(dtype=float)
    n = len(values)
    t_train = np.arange(n, dtype=float).reshape(-1, 1)

    trend_model = LinearRegression()
    trend_model.fit(t_train, values)
    trend_in = np.clip(trend_model.predict(t_train), 1.0, None)

    ratios = pd.Series(values / trend_in, index=train.index.month)
    seasonal_factors = ratios.groupby(level=0).mean()
    # Normalize factors so average equals 1.0
    factor_mean = float(seasonal_factors.mean()) or 1.0
    seasonal_factors = (seasonal_factors / factor_mean).clip(lower=0.1, upper=4.0)

    future_index = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    t_future = np.arange(n, n + horizon, dtype=float).reshape(-1, 1)
    trend_future = np.clip(trend_model.predict(t_future), 0.0, None)
    preds = np.array(
        [
            trend_future[i] * float(seasonal_factors.get(month, 1.0))
            for i, month in enumerate(future_index.month)
        ],
        dtype=float,
    )
    return pd.Series(np.clip(preds, 0.0, None), index=future_index)


def _forecast_random_forest(train: pd.Series, horizon: int) -> pd.Series:
    """Random Forest regressor using calendar + lag features predicted recursively."""
    values = list(train.to_numpy(dtype=float))
    months = list(train.index.month.to_numpy())
    start_lag = 12 if len(values) > 18 else 3

    rows = []
    targets = []
    for i in range(start_lag, len(values)):
        m = months[i]
        lag_1 = values[i - 1]
        lag_12 = values[i - 12] if i >= 12 else values[i - start_lag]
        roll_3 = float(np.mean(values[max(0, i - 3):i]))
        rows.append(
            [
                i,
                np.sin(2.0 * np.pi * m / 12.0),
                np.cos(2.0 * np.pi * m / 12.0),
                ((m - 1) // 3) + 1,
                lag_1,
                lag_12,
                roll_3,
            ]
        )
        targets.append(values[i])

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(np.asarray(rows, dtype=float), np.asarray(targets, dtype=float))

    future_index = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    history = list(values)
    preds: list[float] = []
    base_len = len(values)
    for step, dt in enumerate(future_index):
        idx = base_len + step
        m = dt.month
        lag_1 = history[-1]
        lag_12 = history[-12] if len(history) >= 12 else history[-start_lag]
        roll_3 = float(np.mean(history[-3:]))
        x_step = np.asarray(
            [
                [
                    idx,
                    np.sin(2.0 * np.pi * m / 12.0),
                    np.cos(2.0 * np.pi * m / 12.0),
                    ((m - 1) // 3) + 1,
                    lag_1,
                    lag_12,
                    roll_3,
                ]
            ],
            dtype=float,
        )
        pred = float(max(0.0, model.predict(x_step)[0]))
        preds.append(pred)
        history.append(pred)

    return pd.Series(preds, index=future_index)


def _evaluate_predictions(actual: pd.Series, pred: pd.Series) -> dict[str, float]:
    """Compute business-friendly forecasting accuracy and bias metrics."""
    y_true = actual.to_numpy(dtype=float)
    y_pred = pred.to_numpy(dtype=float)
    errors = y_pred - y_true
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    actual_sum = float(np.sum(np.abs(y_true)))
    wape = float(100.0 * np.sum(abs_errors) / actual_sum) if actual_sum > 0 else 0.0

    denom = np.abs(y_true) + np.abs(y_pred)
    valid = denom > 0
    smape = (
        float(100.0 * np.mean(2.0 * abs_errors[valid] / denom[valid]))
        if np.any(valid)
        else 0.0
    )
    bias = float(np.mean(errors))

    return {
        "MAE ($)": mae,
        "RMSE ($)": rmse,
        "WAPE (%)": wape,
        "sMAPE (%)": smape,
        "Bias ($)": bias,
    }


MODEL_REGISTRY = {
    "Seasonal naive (last year)": _forecast_seasonal_naive,
    "Ridge regression": _forecast_ridge,
    "Trend + seasonal index": _forecast_trend_seasonal_index,
    "Random Forest (lag + season)": _forecast_random_forest,
}

MODEL_DESCRIPTIONS = {
    "Seasonal naive (last year)": (
        "Copies each calendar month from the previous 12 months. Works well when "
        "sales follow strong yearly patterns (such as Q4 holiday peaks)."
    ),
    "Ridge regression": (
        "Fits a regularized linear trend plus smooth sine/cosine seasonal waves. "
        "Balances growth direction with recurring annual cycles."
    ),
    "Trend + seasonal index": (
        "Estimates the long-term sales growth line and scales it by each month's "
        "historical seasonal multiplier (classic retail planning method)."
    ),
    "Random Forest (lag + season)": (
        "Tree-based ML model that learns non-linear relationships from recent sales "
        "lags (1m, 12m, 3m rolling average) and calendar seasonality."
    ),
}


def build_forecast(
    monthly_sales: pd.Series,
    horizon: int = 12,
    holdout_months: int = 12,
) -> ForecastResult:
    """Compare forecasting models on a chronological holdout and forecast ahead."""
    if len(monthly_sales) < 24:
        raise ValueError("At least 24 months of sales data are required to build a forecast.")

    holdout = min(holdout_months, 12, len(monthly_sales) // 2)
    train = monthly_sales.iloc[:-holdout]
    validation_actual = monthly_sales.iloc[-holdout:]

    eval_rows: list[dict[str, object]] = []
    all_val_forecasts: dict[str, pd.Series] = {}
    all_future_forecasts: dict[str, pd.Series] = {}
    all_error_bands: dict[str, float] = {}

    for model_name, forecaster in MODEL_REGISTRY.items():
        val_pred = forecaster(train, holdout)
        val_pred.index = validation_actual.index
        metrics = _evaluate_predictions(validation_actual, val_pred)

        error_band = float(np.quantile(np.abs((validation_actual - val_pred).to_numpy()), 0.80))
        future_pred = forecaster(monthly_sales, horizon)

        all_val_forecasts[model_name] = val_pred
        all_future_forecasts[model_name] = future_pred
        all_error_bands[model_name] = error_band

        eval_rows.append({"Model": model_name, **metrics})

    evaluation = (
        pd.DataFrame(eval_rows)
        .sort_values(["WAPE (%)", "RMSE ($)"], ascending=True)
        .reset_index(drop=True)
    )
    selected_model = str(evaluation.iloc[0]["Model"])
    feature_preview = engineer_monthly_features(monthly_sales)

    return ForecastResult(
        selected_model=selected_model,
        holdout_months=holdout,
        validation_actual=validation_actual,
        validation_forecast=all_val_forecasts[selected_model],
        forecast=all_future_forecasts[selected_model],
        error_band=all_error_bands[selected_model],
        evaluation=evaluation,
        feature_preview=feature_preview,
        all_validation_forecasts=all_val_forecasts,
        all_future_forecasts=all_future_forecasts,
        all_error_bands=all_error_bands,
    )


def compute_seasonality_profile(monthly_sales: pd.Series) -> pd.DataFrame:
    """Average sales and seasonal index by calendar month (Jan–Dec)."""
    df = pd.DataFrame({"Sales": monthly_sales.astype(float)}, index=monthly_sales.index)
    df["Month #"] = df.index.month
    overall_mean = float(df["Sales"].mean()) or 1.0

    grouped = (
        df.groupby("Month #")["Sales"]
        .agg(
            avg_sales="mean",
            min_sales="min",
            max_sales="max",
            total_sales="sum",
        )
        .reindex(range(1, 13), fill_value=0.0)
    )
    total_all = float(grouped["total_sales"].sum()) or 1.0
    grouped["Month"] = MONTH_NAMES
    grouped["Seasonal index"] = (grouped["avg_sales"] / overall_mean * 100.0).round(1)
    grouped["Share of annual (%)"] = (grouped["total_sales"] / total_all * 100.0).round(1)
    return grouped.reset_index()[
        ["Month #", "Month", "avg_sales", "min_sales", "max_sales", "Seasonal index", "Share of annual (%)"]
    ].rename(
        columns={
            "avg_sales": "Average sales ($)",
            "min_sales": "Lowest month ($)",
            "max_sales": "Highest month ($)",
        }
    )


def compute_yoy_monthly(monthly_sales: pd.Series) -> pd.DataFrame:
    """Pivot monthly sales into a wide Month x Year dataframe for ECharts."""
    df = pd.DataFrame({"Sales": monthly_sales.astype(float)}, index=monthly_sales.index)
    df["Year"] = df.index.year.astype(str)
    df["Month #"] = df.index.month
    pivoted = df.pivot_table(index="Month #", columns="Year", values="Sales", aggfunc="sum")
    pivoted = pivoted.reindex(range(1, 13))
    pivoted.insert(0, "Month", MONTH_NAMES)
    return pivoted.reset_index(drop=True)


def compute_quarterly_summary(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales, profit, and orders by Year-Quarter."""
    return (
        orders.groupby("Year-Quarter", as_index=False)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Orders=("Order ID", "nunique"),
            Quantity=("Quantity", "sum"),
        )
        .sort_values("Year-Quarter")
        .reset_index(drop=True)
    )


def compute_weekday_profile(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders, sales, and average order value by day of week."""
    grouped = (
        orders.groupby("Order Weekday")
        .agg(
            Sales=("Sales", "sum"),
            Orders=("Order ID", "nunique"),
            Quantity=("Quantity", "sum"),
        )
        .reindex(range(7), fill_value=0.0)
    )
    grouped["Day"] = WEEKDAY_NAMES
    grouped["Avg sales / order ($)"] = np.where(
        grouped["Orders"] > 0, grouped["Sales"] / grouped["Orders"], 0.0
    )
    return grouped.reset_index()[["Day", "Sales", "Orders", "Quantity", "Avg sales / order ($)"]]


def compute_breakdown(orders: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute sales, profit, margin, quantity, and discount breakdown by dimension."""
    summary = (
        orders.groupby(group_col, as_index=False)
        .agg(
            Orders=("Order ID", "nunique"),
            Customers=("Customer ID", "nunique"),
            Quantity=("Quantity", "sum"),
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Avg_Discount=("Discount", "mean"),
        )
        .sort_values("Sales", ascending=False)
        .reset_index(drop=True)
    )
    summary["Profit margin (%)"] = np.where(
        summary["Sales"] > 0, summary["Profit"] / summary["Sales"] * 100.0, 0.0
    )
    summary["Avg discount (%)"] = summary["Avg_Discount"] * 100.0
    return summary.drop(columns=["Avg_Discount"])


def build_business_insights(
    orders: pd.DataFrame,
    monthly_sales: pd.Series,
    forecast: pd.Series,
    error_band: float,
    model_name: str,
    wape: float,
    bias: float,
) -> dict[str, object]:
    """Generate dynamic, plain-English business planning takeaways."""
    total_forecast = float(forecast.sum())
    avg_forecast = float(forecast.mean())
    peak_month = forecast.idxmax()
    peak_value = float(forecast.max())
    low_month = forecast.idxmin()
    low_value = float(forecast.min())

    # Compare forecast annualized run-rate against last 12 historical months
    last_12_sum = float(monthly_sales.iloc[-12:].sum())
    forecast_run_rate = total_forecast * (12.0 / len(forecast))
    yoy_delta_pct = (
        (forecast_run_rate - last_12_sum) / last_12_sum * 100.0
        if last_12_sum > 0
        else 0.0
    )

    peak_ratio = peak_value / avg_forecast if avg_forecast > 0 else 1.0
    low_ratio = low_value / avg_forecast if avg_forecast > 0 else 1.0

    # Forecast quarter concentration
    fc_df = pd.DataFrame({"Sales": forecast.to_numpy(dtype=float)}, index=forecast.index)
    fc_df["Quarter"] = "Q" + fc_df.index.quarter.astype(str)
    q_totals = fc_df.groupby("Quarter")["Sales"].sum().sort_values(ascending=False)
    top_quarter = str(q_totals.index[0]) if not q_totals.empty else "Q4"
    top_quarter_share = (
        float(q_totals.iloc[0] / total_forecast * 100.0) if total_forecast > 0 else 0.0
    )

    # Identify loss-making sub-categories and top profit drivers
    sub_summary = compute_breakdown(orders, "Sub-Category")
    loss_makers = sub_summary.loc[sub_summary["Profit"] < 0].sort_values("Profit")
    top_profit = sub_summary.sort_values("Profit", ascending=False).head(3)

    if abs(bias) < avg_forecast * 0.03:
        bias_note = "well-balanced (little tendency to over- or under-forecast)"
    elif bias < 0:
        bias_note = (
            f"slightly conservative (under-forecast by ~${abs(bias):,.0f}/month on average); "
            "keep a buffer for upside demand"
        )
    else:
        bias_note = (
            f"slightly optimistic (over-forecast by ~${bias:,.0f}/month on average); "
            "watch carefully to avoid overstocking"
        )

    return {
        "total_forecast": total_forecast,
        "avg_forecast": avg_forecast,
        "last_12_sum": last_12_sum,
        "yoy_delta_pct": yoy_delta_pct,
        "peak_month": peak_month,
        "peak_value": peak_value,
        "peak_ratio": peak_ratio,
        "low_month": low_month,
        "low_value": low_value,
        "low_ratio": low_ratio,
        "error_band": error_band,
        "top_quarter": top_quarter,
        "top_quarter_share": top_quarter_share,
        "bias_note": bias_note,
        "model_name": model_name,
        "wape": wape,
        "loss_makers": loss_makers,
        "top_profit": top_profit,
    }
