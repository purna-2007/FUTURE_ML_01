"""Sales & Demand Forecasting Dashboard for Businesses.

Built for Future Interns — Machine Learning Task 1 (2026) using
`dataset/Sample - Superstore.csv` (or an optional uploaded CSV).
"""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from forecasting import (
    DATASET_PATH,
    MODEL_DESCRIPTIONS,
    MODEL_REGISTRY,
    DataCleaningReport,
    ForecastResult,
    aggregate_monthly_sales,
    build_business_insights,
    build_forecast,
    compute_breakdown,
    compute_quarterly_summary,
    compute_seasonality_profile,
    compute_weekday_profile,
    compute_yoy_monthly,
    load_orders_with_report,
)

st.set_page_config(
    page_title="Superstore sales & demand forecast",
    page_icon=":material/insights:",
    layout="wide",
)

AUTO_MODEL_LABEL = "Auto (lowest holdout WAPE)"
VIEW_OPTIONS = [
    "Forecast",
    "Trends & seasonality",
    "Business planning",
    "Model performance",
    "Data & explorer",
]

FILTER_DEFAULTS = {
    "region": "All",
    "category": "All",
    "sub_category": "All",
    "segment": "All",
    "horizon": 12,
    "model_choice": AUTO_MODEL_LABEL,
}


@st.cache_data(show_spinner="Loading and cleaning Superstore dataset...")
def load_default_data(dataset_path: str, modified_ns: int) -> tuple[pd.DataFrame, DataCleaningReport]:
    """Cache the local Superstore CSV and reload automatically if the file changes."""
    return load_orders_with_report(dataset_path)


@st.cache_data(show_spinner="Cleaning uploaded dataset...")
def load_uploaded_data(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, DataCleaningReport]:
    """Cache an uploaded CSV file by its contents and filename."""
    return load_orders_with_report(BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def get_forecast(monthly_sales: pd.Series, horizon: int) -> ForecastResult:
    """Cache chronological holdout evaluation and future forecasts."""
    return build_forecast(monthly_sales, horizon=horizon)


def money(value: float) -> str:
    """Format a USD figure cleanly without decimals."""
    return f"${value:,.0f}"


def money_signed(value: float) -> str:
    """Format a signed USD delta cleanly."""
    sign = "+" if value > 0 else ""
    return f"{sign}${value:,.0f}"


def reset_filters() -> None:
    """Reset sidebar filters and forecast controls back to defaults."""
    for key, default_val in FILTER_DEFAULTS.items():
        st.session_state[f"flt_{key}"] = default_val
    st.session_state["sim_demand_pct"] = 0
    st.session_state["sim_buffer_pct"] = 10


def _ensure_state() -> None:
    for key, default_val in FILTER_DEFAULTS.items():
        state_key = f"flt_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = default_val
    if "sim_demand_pct" not in st.session_state:
        st.session_state["sim_demand_pct"] = 0
    if "sim_buffer_pct" not in st.session_state:
        st.session_state["sim_buffer_pct"] = 10


def render_forecast_fan_chart(
    monthly_sales: pd.Series,
    val_forecast: pd.Series,
    future_forecast: pd.Series,
    error_band: float,
    model_name: str,
) -> None:
    """Draw historical sales, holdout check, future forecast, and planning band."""
    chart_dates = pd.date_range(
        monthly_sales.index.min(), future_forecast.index.max(), freq="MS"
    )
    low = (future_forecast - error_band).clip(lower=0.0)
    high = future_forecast + error_band

    chart_data = pd.DataFrame(index=chart_dates)
    chart_data.index.name = "Month"
    chart_data["Historical sales"] = monthly_sales
    chart_data["Holdout check"] = val_forecast
    chart_data["Future forecast"] = future_forecast
    chart_data["Planning low"] = low
    chart_data["Band width"] = high - low
    chart_data["Planning high"] = high
    chart_data = chart_data.reset_index()

    st.echarts_chart(
        {
            "dataset": {"source": chart_data},
            "legend": {"top": 2},
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "grid": {"top": 44, "left": 68, "right": 24, "bottom": 68},
            "dataZoom": [
                {"type": "inside"},
                {"type": "slider", "height": 20, "bottom": 12},
            ],
            "xAxis": {"type": "time"},
            "yAxis": {
                "type": "value",
                "name": "Sales (USD)",
                "axisLabel": {"formatter": "dollar"},
            },
            "series": [
                {
                    "type": "line",
                    "name": "Planning range",
                    "stack": "planning_band",
                    "stackStrategy": "all",
                    "showSymbol": False,
                    "lineStyle": {"width": 0},
                    "tooltip": {"show": False},
                    "encode": {"x": "Month", "y": "Planning low"},
                },
                {
                    "type": "line",
                    "name": "Planning range",
                    "stack": "planning_band",
                    "stackStrategy": "all",
                    "showSymbol": False,
                    "lineStyle": {"width": 0},
                    "areaStyle": {"opacity": 0.18},
                    "tooltip": {"show": False},
                    "encode": {"x": "Month", "y": "Band width"},
                },
                {
                    "type": "line",
                    "name": "Historical sales",
                    "showSymbol": False,
                    "smooth": False,
                    "encode": {
                        "x": "Month",
                        "y": "Historical sales",
                        "tooltip": ["Historical sales"],
                    },
                },
                {
                    "type": "line",
                    "name": "Holdout check",
                    "showSymbol": True,
                    "symbolSize": 5,
                    "lineStyle": {"type": "dotted", "width": 2},
                    "encode": {
                        "x": "Month",
                        "y": "Holdout check",
                        "tooltip": ["Holdout check"],
                    },
                },
                {
                    "type": "line",
                    "name": "Future forecast",
                    "showSymbol": True,
                    "symbolSize": 6,
                    "lineStyle": {"type": "dashed", "width": 3},
                    "encode": {
                        "x": "Month",
                        "y": "Future forecast",
                        "tooltip": ["Planning high", "Future forecast", "Planning low"],
                    },
                    "markArea": {
                        "silent": True,
                        "label": {"formatter": "Forecast horizon", "position": "top"},
                        "data": [
                            [
                                {"xAxis": future_forecast.index[0].isoformat()},
                                {"xAxis": future_forecast.index[-1].isoformat()},
                            ]
                        ],
                    },
                },
            ],
        },
        height=430,
        alt=(
            f"Monthly historical sales, holdout check, and future sales forecast "
            f"with planning range using {model_name}"
        ),
        key="main_forecast_fan_chart",
    )


def render_forecast_view(
    orders: pd.DataFrame,
    monthly_sales: pd.Series,
    result: ForecastResult,
    model_name: str,
    horizon: int,
) -> None:
    """Executive forecast overview with KPIs, fan chart, takeaways, and table."""
    val_pred = result.all_validation_forecasts[model_name]
    future_pred = result.all_future_forecasts[model_name]
    error_band = result.all_error_bands[model_name]

    eval_indexed = result.evaluation.set_index("Model")
    wape = float(eval_indexed.loc[model_name, "WAPE (%)"])
    mae = float(eval_indexed.loc[model_name, "MAE ($)"])
    bias = float(eval_indexed.loc[model_name, "Bias ($)"])

    insights = build_business_insights(
        orders=orders,
        monthly_sales=monthly_sales,
        forecast=future_pred,
        error_band=error_band,
        model_name=model_name,
        wape=wape,
        bias=bias,
    )
    yoy_pct = float(insights["yoy_delta_pct"])
    peak_month: pd.Timestamp = insights["peak_month"]  # type: ignore[assignment]
    low_month: pd.Timestamp = insights["low_month"]  # type: ignore[assignment]

    with st.container(horizontal=True):
        st.metric(
            "Expected total sales",
            money(float(insights["total_forecast"])),
            delta=f"{yoy_pct:+.1f}% vs last 12m pace",
            delta_color="normal",
            help=(
                f"Projected revenue over the next {horizon} month(s), compared on an "
                "annualized pace to the latest 12 historical months."
            ),
            border=True,
        )
        st.metric(
            "Average per month",
            money(float(insights["avg_forecast"])),
            delta=f"Range ±{money(error_band)}",
            delta_color="off",
            chart_data=[float(v) for v in future_pred.to_numpy()],
            chart_type="line",
            help="Average expected monthly revenue with the 80th-percentile historical error band.",
            border=True,
        )
        st.metric(
            "Peak demand month",
            peak_month.strftime("%b %Y"),
            delta=f"{money(float(insights['peak_value']))} expected",
            delta_color="off",
            help=f"Lowest expected month: {low_month:%b %Y} ({money(float(insights['low_value']))}).",
            border=True,
        )
        st.metric(
            "Holdout error (WAPE)",
            f"{wape:.1f}%",
            delta=f"MAE {money(mae)}/mo",
            delta_color="off",
            help=(
                "Weighted Absolute Percentage Error measured on the latest "
                f"{result.holdout_months} months kept out of training. Lower is better."
            ),
            border=True,
        )

    with st.card(
        "Sales outlook and recent accuracy check",
        icon=":material/monitoring:",
        caption=(
            f"Active model: {model_name} · Shaded band reflects the 80th-percentile "
            "holdout error (planning range, not a formal confidence interval)"
        ),
    ):
        render_forecast_fan_chart(monthly_sales, val_pred, future_pred, error_band, model_name)

    with st.card(
        "What this forecast means for your business",
        icon=":material/lightbulb:",
        caption="Auto-generated executive summary based on your active filters",
    ):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**Peak & low timing**")
            st.write(
                f"Demand is expected to peak in **{peak_month:%B %Y}** "
                f"({money(float(insights['peak_value']))}, {float(insights['peak_ratio']):.2f}× "
                f"the monthly average) and dip lowest in **{low_month:%B %Y}** "
                f"({money(float(insights['low_value']))})."
            )
        with c2:
            st.markdown("**Quarterly concentration**")
            st.write(
                f"**{insights['top_quarter']}** accounts for "
                f"**{float(insights['top_quarter_share']):.1f}%** of the forecast total. "
                "Front-load inventory procurement 4–6 weeks before your strongest quarter."
            )
        with c3:
            st.markdown("**Planning caution**")
            st.write(
                f"On the last {result.holdout_months} months, **{model_name}** was "
                f"{insights['bias_note']}. Re-run this forecast monthly as new actuals arrive."
            )

    # Monthly forecast table + comparison with previous year same month
    prior_lookup = {
        (dt.month): float(val)
        for dt, val in monthly_sales.iloc[-12:].items()
    }
    forecast_rows = []
    for dt, val in future_pred.items():
        val_f = float(val)
        low_v = max(0.0, val_f - error_band)
        high_v = val_f + error_band
        prev_year = prior_lookup.get(dt.month, 0.0)
        yoy_diff = (val_f - prev_year) / prev_year * 100.0 if prev_year > 0 else 0.0
        forecast_rows.append(
            {
                "Month": dt,
                "Forecast sales ($)": val_f,
                "Planning low ($)": low_v,
                "Planning high ($)": high_v,
                "Last year same month ($)": prev_year,
                "Change vs last year (%)": yoy_diff,
                "Quarter": f"Q{dt.quarter}",
            }
        )
    forecast_table = pd.DataFrame(forecast_rows)

    with st.card(
        "Monthly forecast schedule",
        icon=":material/calendar_month:",
        caption=f"{horizon}-month planning table ready to share or export",
    ) as card:
        card.header_extras.download_button(
            "Export CSV",
            data=forecast_table.to_csv(index=False, date_format="%Y-%m-%d"),
            file_name="superstore_sales_forecast.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.dataframe(
            forecast_table,
            hide_index=True,
            alt=f"Monthly sales estimates, planning ranges, and year-over-year changes for {horizon} months",
            column_config={
                "Month": st.column_config.DateColumn("Month", format="MMM YYYY"),
                "Forecast sales ($)": st.column_config.NumberColumn(
                    "Forecast sales", format="dollar"
                ),
                "Planning low ($)": st.column_config.NumberColumn(
                    "Planning low", format="dollar"
                ),
                "Planning high ($)": st.column_config.NumberColumn(
                    "Planning high", format="dollar"
                ),
                "Last year same month ($)": st.column_config.NumberColumn(
                    "Same month last yr", format="dollar"
                ),
                "Change vs last year (%)": st.column_config.NumberColumn(
                    "vs last yr", format="%+.1f%%"
                ),
                "Quarter": st.column_config.TextColumn("Quarter"),
            },
        )


def render_trends_view(
    orders: pd.DataFrame,
    monthly_sales: pd.Series,
    result: ForecastResult,
) -> None:
    """Trends, seasonality indices, YoY patterns, and engineered time features."""
    seasonality = compute_seasonality_profile(monthly_sales)
    yoy_df = compute_yoy_monthly(monthly_sales)
    quarterly_df = compute_quarterly_summary(orders)
    weekday_df = compute_weekday_profile(orders)

    top_season = seasonality.sort_values("Seasonal index", ascending=False).iloc[0]
    low_season = seasonality.sort_values("Seasonal index", ascending=True).iloc[0]
    top_day = weekday_df.sort_values("Sales", ascending=False).iloc[0]

    with st.container(horizontal=True):
        st.metric(
            "Strongest calendar month",
            str(top_season["Month"]),
            delta=f"Index {float(top_season['Seasonal index']):.0f} (avg = 100)",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Slowest calendar month",
            str(low_season["Month"]),
            delta=f"Index {float(low_season['Seasonal index']):.0f} (avg = 100)",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Peak month share",
            f"{float(top_season['Share of annual (%)']):.1f}%",
            delta="of total annual sales",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Busiest order weekday",
            str(top_day["Day"]),
            delta=f"{int(top_day['Orders']):,} unique orders",
            delta_color="off",
            border=True,
        )

    col_l, col_r = st.columns(2)
    with col_l.card(
        "Seasonal index by month",
        icon=":material/waves:",
        caption="100 = average month · Above 100 indicates seasonal surge",
    ):
        st.echarts_chart(
            {
                "dataset": {"source": seasonality},
                "tooltip": {"trigger": "axis"},
                "grid": {"top": 28, "left": 56, "right": 20, "bottom": 36},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "Index"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Seasonal index",
                        "encode": {
                            "x": "Month",
                            "y": "Seasonal index",
                            "tooltip": [
                                "Seasonal index",
                                "Average sales ($)",
                                "Share of annual (%)",
                            ],
                        },
                        "markLine": {
                            "silent": True,
                            "data": [{"yAxis": 100, "name": "Average"}],
                        },
                    }
                ],
            },
            height=330,
            alt=(
                f"Monthly seasonal index showing {top_season['Month']} highest "
                f"and {low_season['Month']} lowest relative to the average month"
            ),
            key="seasonality_bar_chart",
        )

    with col_r.card(
        "Year-over-year monthly sales",
        icon=":material/stacked_line_chart:",
        caption="Compare how each calendar month evolved across years",
    ):
        year_cols = [c for c in yoy_df.columns if c != "Month"]
        st.echarts_chart(
            {
                "dataset": {"source": yoy_df},
                "legend": {"top": 2},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 42, "left": 68, "right": 20, "bottom": 36},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "line",
                        "name": yr,
                        "showSymbol": True,
                        "symbolSize": 5,
                        "encode": {"x": "Month", "y": yr},
                    }
                    for yr in year_cols
                ],
            },
            height=330,
            alt="Year-over-year monthly sales trends comparing historical years from January to December",
            key="yoy_line_chart",
        )

    col_q, col_w = st.columns(2)
    with col_q.card(
        "Quarterly sales and profit",
        icon=":material/bar_chart:",
        caption="Spot recurring Q4 revenue spikes and margin changes",
    ):
        st.echarts_chart(
            {
                "dataset": {"source": quarterly_df},
                "legend": {"top": 2},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 42, "left": 68, "right": 20, "bottom": 48},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 35}},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Sales",
                        "encode": {"x": "Year-Quarter", "y": "Sales"},
                    },
                    {
                        "type": "bar",
                        "name": "Profit",
                        "encode": {"x": "Year-Quarter", "y": "Profit"},
                    },
                ],
            },
            height=320,
            alt="Quarterly sales and profit across historical quarters",
            key="quarterly_bar_chart",
        )

    with col_w.card(
        "Sales by order weekday",
        icon=":material/schedule:",
        caption="Helpful for weekly fulfillment, warehouse, and support scheduling",
    ):
        st.echarts_chart(
            {
                "dataset": {"source": weekday_df},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 28, "left": 68, "right": 20, "bottom": 36},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Total sales",
                        "encode": {
                            "x": "Day",
                            "y": "Sales",
                            "tooltip": ["Sales", "Orders", "Avg sales / order ($)"],
                        },
                    }
                ],
            },
            height=320,
            alt="Total sales by day of the week to guide staffing and fulfillment",
            key="weekday_bar_chart",
        )

    with st.card(
        "Time-based engineered features",
        icon=":material/engineering:",
        caption=(
            "ML-ready calendar, cyclic seasonality, lag, and rolling features "
            "built from historical monthly sales (no future data leakage)"
        ),
    ):
        st.dataframe(
            result.feature_preview.tail(18),
            hide_index=True,
            alt="Engineered time-series features for the latest 18 months",
            column_config={
                "Month": st.column_config.DateColumn("Month", format="MMM YYYY"),
                "Sales": st.column_config.NumberColumn("Sales", format="dollar"),
                "Lag 1m ($)": st.column_config.NumberColumn("Lag 1m", format="dollar"),
                "Lag 3m ($)": st.column_config.NumberColumn("Lag 3m", format="dollar"),
                "Lag 12m ($)": st.column_config.NumberColumn("Lag 12m", format="dollar"),
                "Rolling 3m avg ($)": st.column_config.NumberColumn(
                    "Rolling 3m avg", format="dollar"
                ),
                "Rolling 6m avg ($)": st.column_config.NumberColumn(
                    "Rolling 6m avg", format="dollar"
                ),
                "Season sin (12m)": st.column_config.NumberColumn("sin(12m)", format="%.3f"),
                "Season cos (12m)": st.column_config.NumberColumn("cos(12m)", format="%.3f"),
                "Q4 peak flag": st.column_config.CheckboxColumn("Q4 peak"),
            },
        )


def render_planning_view(
    orders: pd.DataFrame,
    monthly_sales: pd.Series,
    result: ForecastResult,
    model_name: str,
) -> None:
    """Actionable business planning, scenario simulator, and category/margin breakdowns."""
    future_pred = result.all_future_forecasts[model_name]
    error_band = result.all_error_bands[model_name]
    eval_indexed = result.evaluation.set_index("Model")
    wape = float(eval_indexed.loc[model_name, "WAPE (%)"])
    bias = float(eval_indexed.loc[model_name, "Bias ($)"])

    insights = build_business_insights(
        orders=orders,
        monthly_sales=monthly_sales,
        forecast=future_pred,
        error_band=error_band,
        model_name=model_name,
        wape=wape,
        bias=bias,
    )

    peak_month: pd.Timestamp = insights["peak_month"]  # type: ignore[assignment]
    low_month: pd.Timestamp = insights["low_month"]  # type: ignore[assignment]
    loss_makers: pd.DataFrame = insights["loss_makers"]  # type: ignore[assignment]
    top_profit: pd.DataFrame = insights["top_profit"]  # type: ignore[assignment]

    # Interactive what-if scenario simulator
    with st.card(
        "What-if demand scenario simulator",
        icon=":material/tune:",
        caption="Test upside/downside demand shifts and safety-stock buffers for inventory planning",
    ):
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            demand_pct = st.slider(
                "Expected demand adjustment (%)",
                min_value=-30,
                max_value=40,
                step=5,
                key="sim_demand_pct",
                help="Simulate a promotion, new product launch, or market slowdown.",
            )
        with s_col2:
            buffer_pct = st.slider(
                "Safety-stock buffer (%)",
                min_value=0,
                max_value=30,
                step=5,
                key="sim_buffer_pct",
                help="Extra stock held above the scenario forecast to avoid stockouts.",
            )
        with s_col3:
            baseline_total = float(future_pred.sum())
            adj_series = future_pred * (1.0 + demand_pct / 100.0)
            stock_series = adj_series * (1.0 + buffer_pct / 100.0)
            adj_total = float(adj_series.sum())
            stock_total = float(stock_series.sum())
            st.metric(
                "Scenario revenue target",
                money(adj_total),
                delta=f"{money_signed(adj_total - baseline_total)} vs baseline",
                delta_color="normal",
                border=True,
            )

        sim_df = pd.DataFrame(
            {
                "Month": future_pred.index,
                "Baseline forecast": future_pred.to_numpy(dtype=float),
                "Adjusted scenario": adj_series.to_numpy(dtype=float),
                "Stock target w/ buffer": stock_series.to_numpy(dtype=float),
            }
        )
        st.echarts_chart(
            {
                "dataset": {"source": sim_df},
                "legend": {"top": 2},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 42, "left": 68, "right": 24, "bottom": 36},
                "xAxis": {"type": "time"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "line",
                        "name": "Baseline forecast",
                        "lineStyle": {"type": "dotted"},
                        "encode": {"x": "Month", "y": "Baseline forecast"},
                    },
                    {
                        "type": "line",
                        "name": "Adjusted scenario",
                        "lineStyle": {"width": 3},
                        "encode": {"x": "Month", "y": "Adjusted scenario"},
                    },
                    {
                        "type": "line",
                        "name": "Stock target w/ buffer",
                        "lineStyle": {"type": "dashed", "width": 2},
                        "encode": {"x": "Month", "y": "Stock target w/ buffer"},
                    },
                ],
            },
            height=300,
            alt="Comparison of baseline forecast, adjusted demand scenario, and buffered inventory target",
            key="scenario_sim_chart",
        )
        st.caption(
            f"Recommended inventory value coverage across the horizon with a {buffer_pct}% buffer: "
            f"**{money(stock_total)}** (avg **{money(stock_total / len(future_pred))}/month**)."
        )

    st.subheader("Business planning playbook")
    p1, p2 = st.columns(2)
    with p1.card("Inventory planning", icon=":material/inventory_2:", caption="Prevent stockouts & overstock"):
        st.write(
            f"- **Pre-order window:** Increase supplier orders 4–6 weeks before **{peak_month:%B %Y}** "
            f"({money(float(insights['peak_value']))} expected).\n"
            f"- **Off-peak trim:** Scale back slow-moving purchases around **{low_month:%B %Y}** "
            f"({money(float(insights['low_value']))}) to avoid tied-up warehouse capital.\n"
            f"- **Safety range:** Keep buffer capacity around **±{money(error_band)}/month** "
            "based on historical holdout errors."
        )
    with p2.card("Cash flow planning", icon=":material/account_balance_wallet:", caption="Align working capital"):
        st.write(
            f"- **Peak inflow:** **{insights['top_quarter']}** generates "
            f"**{float(insights['top_quarter_share']):.1f}%** of projected sales.\n"
            f"- **Low-season reserve:** Hold working-capital reserves entering **{low_month:%B %Y}** "
            "when revenue runs below average.\n"
            "- **Budget anchor:** Plan fixed operating costs using the *Planning low* column "
            "and treat the *Forecast* column as your target."
        )

    p3, p4 = st.columns(2)
    with p3.card("Staffing & fulfillment", icon=":material/groups:", caption="Match capacity to demand"):
        peak_ratio = float(insights["peak_ratio"])
        low_ratio = float(insights["low_ratio"])
        st.write(
            f"- **Workload swing:** Peak month volume is **{peak_ratio:.2f}×** the monthly average, "
            f"while the slowest month is **{low_ratio:.2f}×**.\n"
            f"- **Flexible staffing:** Schedule seasonal warehouse/support staff ahead of "
            f"**{peak_month:%B %Y}** rather than carrying peak headcount year-round.\n"
            "- **Carrier SLAs:** Lock shipping capacity early for Q4 order surges."
        )
    with p4.card("Margin & risk alerts", icon=":material/warning:", caption="Protect profitability"):
        top_names = ", ".join(top_profit["Sub-Category"].astype(str).tolist())
        if not loss_makers.empty:
            loss_lines = [
                f"**{row['Sub-Category']}** ({money(float(row['Profit']))} profit, "
                f"{float(row['Avg discount (%)']):.0f}% avg discount)"
                for _, row in loss_makers.head(3).iterrows()
            ]
            st.write(
                f"- **Top profit drivers:** {top_names}.\n"
                f"- **Loss-making sub-categories:** {'; '.join(loss_lines)}.\n"
                "- **Action:** Review discounting before scaling inventory on negative-margin lines."
            )
        else:
            st.write(
                f"- **Top profit drivers:** {top_names}.\n"
                "- **No loss-making sub-categories** in the currently filtered slice.\n"
                "- **Action:** Continue monitoring discounts to protect gross margin."
            )

    # Interactive dimension breakdown
    with st.card(
        "Sales and profit breakdown",
        icon=":material/pie_chart:",
        caption="Compare revenue, profit, margin %, and discounts across business segments",
    ) as card:
        dimension = card.header_extras.segmented_control(
            "Breakdown dimension",
            ["Category", "Sub-Category", "Region", "Segment"],
            default="Sub-Category",
            required=True,
            label_visibility="collapsed",
            key="breakdown_dim",
        )
        dim_df = compute_breakdown(orders, dimension)
        chart_h = max(260, 56 + 24 * len(dim_df))
        st.echarts_chart(
            {
                "dataset": {"source": dim_df.sort_values("Sales", ascending=True)},
                "legend": {"top": 2},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 38, "left": 118, "right": 28, "bottom": 32},
                "xAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Sales",
                        "encode": {"x": "Sales", "y": dimension},
                    },
                    {
                        "type": "bar",
                        "name": "Profit",
                        "encode": {"x": "Profit", "y": dimension},
                    },
                ],
            },
            height=chart_h,
            alt=f"Sales and profit breakdown by {dimension}",
            key="dimension_breakdown_chart",
        )
        st.dataframe(
            dim_df,
            hide_index=True,
            alt=f"Detailed sales, profit, margin, and discount summary by {dimension}",
            column_config={
                "Orders": st.column_config.NumberColumn("Orders", format="%d"),
                "Customers": st.column_config.NumberColumn("Customers", format="%d"),
                "Quantity": st.column_config.NumberColumn("Qty", format="%d"),
                "Sales": st.column_config.NumberColumn("Sales", format="dollar"),
                "Profit": st.column_config.NumberColumn("Profit", format="dollar"),
                "Profit margin (%)": st.column_config.NumberColumn("Margin", format="%.1f%%"),
                "Avg discount (%)": st.column_config.NumberColumn("Avg discount", format="%.1f%%"),
            },
        )


def render_model_performance_view(
    result: ForecastResult,
    active_model: str,
    missing_months: int,
) -> None:
    """Model comparison table, backtest curves, residual errors, and methodology."""
    winner = result.selected_model
    st.info(
        f"**Recommended model: {winner}** (lowest WAPE on the latest "
        f"{result.holdout_months}-month chronological holdout). "
        f"Currently displaying: **{active_model}**. "
        f"Missing calendar months filled with zero sales: **{missing_months}**.",
        title="Holdout selection summary",
        icon=":material/verified:",
    )

    with st.card(
        "Model accuracy leaderboard",
        icon=":material/leaderboard:",
        caption=(
            f"All models trained before the latest {result.holdout_months} months. "
            "Lower MAE, RMSE, WAPE, and sMAPE mean smaller forecast errors."
        ),
    ):
        eval_display = result.evaluation.copy()
        eval_display["Selected"] = eval_display["Model"].apply(
            lambda m: "Best (auto)" if m == winner else ("Active" if m == active_model else "")
        )
        st.dataframe(
            eval_display,
            hide_index=True,
            alt="Forecasting model accuracy comparison on the chronological holdout",
            column_config={
                "Model": st.column_config.TextColumn("Model"),
                "Selected": st.column_config.TextColumn("Status"),
                "MAE ($)": st.column_config.NumberColumn("MAE", format="dollar"),
                "RMSE ($)": st.column_config.NumberColumn("RMSE", format="dollar"),
                "WAPE (%)": st.column_config.NumberColumn("WAPE", format="%.1f%%"),
                "sMAPE (%)": st.column_config.NumberColumn("sMAPE", format="%.1f%%"),
                "Bias ($)": st.column_config.NumberColumn("Average bias", format="dollar"),
            },
        )

    c_left, c_right = st.columns(2)
    with c_left.card(
        "Holdout: actual vs all models",
        icon=":material/show_chart:",
        caption="Compare how closely each model tracked the latest unseen months",
    ):
        backtest_df = pd.DataFrame({"Month": result.validation_actual.index})
        backtest_df["Actual"] = result.validation_actual.to_numpy(dtype=float)
        for m_name, m_series in result.all_validation_forecasts.items():
            backtest_df[m_name] = m_series.to_numpy(dtype=float)

        series_cfg = [
            {
                "type": "line",
                "name": "Actual",
                "lineStyle": {"width": 3},
                "symbolSize": 6,
                "encode": {"x": "Month", "y": "Actual"},
            }
        ]
        for m_name in result.all_validation_forecasts:
            series_cfg.append(
                {
                    "type": "line",
                    "name": m_name,
                    "lineStyle": {
                        "type": "solid" if m_name == active_model else "dashed",
                        "width": 2.5 if m_name == active_model else 1.5,
                    },
                    "showSymbol": m_name == active_model,
                    "encode": {"x": "Month", "y": m_name},
                }
            )
        st.echarts_chart(
            {
                "dataset": {"source": backtest_df},
                "legend": {"top": 2, "type": "scroll"},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 48, "left": 68, "right": 20, "bottom": 36},
                "xAxis": {"type": "time"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": series_cfg,
            },
            height=340,
            alt="Actual sales versus holdout predictions for all four forecasting models",
            key="holdout_models_chart",
        )

    with c_right.card(
        f"Monthly error: {active_model}",
        icon=":material/analytics:",
        caption="Positive = over-forecast (overstock risk) · Negative = under-forecast (stockout risk)",
    ):
        val_pred = result.all_validation_forecasts[active_model]
        err_df = pd.DataFrame(
            {
                "Month": result.validation_actual.index,
                "Forecast error ($)": (val_pred - result.validation_actual).to_numpy(dtype=float),
            }
        )
        st.echarts_chart(
            {
                "dataset": {"source": err_df},
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "grid": {"top": 28, "left": 68, "right": 20, "bottom": 36},
                "xAxis": {"type": "time"},
                "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "Forecast error",
                        "encode": {"x": "Month", "y": "Forecast error ($)"},
                        "markLine": {"silent": True, "data": [{"yAxis": 0}]},
                    }
                ],
            },
            height=340,
            alt=f"Monthly holdout forecast errors for {active_model}",
            key="holdout_error_bars",
        )

    m_col1, m_col2 = st.columns(2)
    with m_col1.card("Metric guide (plain English)", icon=":material/menu_book:", caption="How to read forecast accuracy"):
        st.table(
            {
                "MAE": "Average dollar miss per month (ignoring direction).",
                "RMSE": "Similar to MAE, but penalizes big single-month misses more heavily.",
                "WAPE": "Total dollar error ÷ total actual sales. Easy to compare across slices.",
                "sMAPE": "Balanced percentage error across high- and low-sales months.",
                "Average bias": "Negative = tends to under-forecast; positive = tends to over-forecast.",
            },
            border="horizontal",
            alt="Plain-English definitions of MAE, RMSE, WAPE, sMAPE, and bias",
        )
    with m_col2.card("Models compared", icon=":material/psychology:", caption="Why multiple approaches are evaluated"):
        st.table(
            MODEL_DESCRIPTIONS,
            border="horizontal",
            alt="Descriptions of the four forecasting models evaluated",
        )


def render_data_explorer_view(
    orders: pd.DataFrame,
    report: DataCleaningReport,
    missing_months: int,
) -> None:
    """Data cleaning audit, missing value report, and searchable order explorer."""
    with st.container(horizontal=True):
        st.metric("Raw CSV rows", f"{report.raw_rows:,}", border=True)
        st.metric("Clean usable rows", f"{report.cleaned_rows:,}", border=True)
        st.metric("Duplicates removed", f"{report.duplicate_rows:,}", border=True)
        st.metric(
            "Invalid / non-positive",
            f"{report.invalid_date_rows + report.invalid_sales_rows + report.non_positive_sales_rows:,}",
            border=True,
        )
        st.metric("Zero-sales months filled", f"{missing_months:,}", border=True)

    c_audit, c_cat = st.columns(2)
    with c_audit.card(
        "Data cleaning checklist",
        icon=":material/fact_check:",
        caption=f"Encoding used: {report.encoding_used} · {report.date_min:%b %Y} to {report.date_max:%b %Y}",
    ):
        st.table(
            {
                ":material/check_circle: Date parsing": "Converted `Order Date` & `Ship Date` to timestamps; removed invalid rows.",
                ":material/check_circle: Target validation": "Coerced `Sales` to numeric; dropped missing or non-positive values.",
                ":material/check_circle: Missing detail values": f"Filled {report.missing_detail_values:,} missing numeric detail value(s) with 0.",
                ":material/check_circle: Calendar continuity": f"Inserted {missing_months} missing month(s) with $0 sales so seasonality aligns.",
                ":material/check_circle: Dataset coverage": (
                    f"{report.total_orders:,} orders · {report.total_customers:,} customers · "
                    f"{report.total_products:,} products."
                ),
            },
            border="horizontal",
            alt="Summary of data cleaning steps applied to the Superstore dataset",
        )

    with c_cat.card(
        "Missing values in raw CSV",
        icon=":material/troubleshoot:",
        caption="Column-level audit before cleaning",
    ):
        st.dataframe(
            report.missing_by_column,
            hide_index=True,
            height=265,
            alt="Count and percentage of missing values for each column in the raw dataset",
            column_config={
                "Missing values": st.column_config.NumberColumn("Missing", format="%d"),
                "Missing (%)": st.column_config.NumberColumn("Missing %", format="%.2f%%"),
            },
        )

    with st.card(
        "Explore filtered orders",
        icon=":material/table_view:",
        caption="Search by Order ID, Product Name, City, State, or Customer Name",
    ) as card:
        search_query = st.text_input(
            "Search orders",
            placeholder="Type a product, order ID, city, or customer...",
            icon=":material/search:",
            key="order_search_input",
        )
        detail_cols = [
            col
            for col in [
                "Order Date",
                "Order ID",
                "Customer Name",
                "City",
                "State",
                "Region",
                "Segment",
                "Category",
                "Sub-Category",
                "Product Name",
                "Sales",
                "Quantity",
                "Discount",
                "Profit",
            ]
            if col in orders.columns
        ]
        display_df = orders[detail_cols].sort_values("Order Date", ascending=False)
        if search_query.strip():
            q = search_query.strip().lower()
            search_cols = [
                c
                for c in ["Order ID", "Customer Name", "Product Name", "City", "State"]
                if c in display_df.columns
            ]
            mask = pd.Series(False, index=display_df.index)
            for col in search_cols:
                mask = mask | display_df[col].astype(str).str.lower().str.contains(q, na=False)
            display_df = display_df.loc[mask]

        card.header_extras.download_button(
            "Export CSV",
            data=display_df.to_csv(index=False, date_format="%Y-%m-%d"),
            file_name="superstore_filtered_orders.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.caption(f"Showing **{len(display_df):,}** matching order rows.")
        st.dataframe(
            display_df,
            hide_index=True,
            height=400,
            alt="Searchable Superstore order rows matching the active filters",
            column_config={
                "Order Date": st.column_config.DateColumn("Order date", format="MMM DD, YYYY"),
                "Sales": st.column_config.NumberColumn("Sales", format="dollar"),
                "Quantity": st.column_config.NumberColumn("Qty", format="%d"),
                "Discount": st.column_config.NumberColumn("Discount", format="percent"),
                "Profit": st.column_config.NumberColumn("Profit", format="dollar"),
            },
        )


# ---------------------------------------------------------------------------
# App entry point (top-level script)
# ---------------------------------------------------------------------------
_ensure_state()

with st.sidebar:
    st.markdown("### :material/insights: Sales Forecast Studio")
    st.caption("Future Interns · Machine Learning Task 1 (2026)")

    data_source = st.segmented_control(
        "Data source",
        ["Superstore CSV", "Upload CSV"],
        default="Superstore CSV",
        required=True,
        key="data_source_choice",
    )

    uploaded_file = None
    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload sales CSV",
            type=["csv"],
            help="Needs columns: Order Date, Sales, Region, Category, Segment.",
        )

    if data_source == "Upload CSV" and uploaded_file is not None:
        try:
            orders, report = load_uploaded_data(uploaded_file.getvalue(), uploaded_file.name)
            source_label = uploaded_file.name
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not read uploaded CSV: {error}", title="Invalid file")
            st.stop()
    else:
        if not DATASET_PATH.is_file():
            st.error(
                f"Could not find `{DATASET_PATH}`. Keep `Sample - Superstore.csv` inside "
                "the project's `dataset` folder.",
                title="Dataset not found",
            )
            st.stop()
        try:
            orders, report = load_default_data(
                str(DATASET_PATH), DATASET_PATH.stat().st_mtime_ns
            )
            source_label = "dataset/Sample - Superstore.csv"
        except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
            st.error(f"Could not prepare the Superstore dataset: {error}", title="Data error")
            st.stop()

    st.space("small")
    st.markdown("**Business filters**")
    region_options = ["All", *sorted(orders["Region"].unique())]
    category_options = ["All", *sorted(orders["Category"].unique())]
    segment_options = ["All", *sorted(orders["Segment"].unique())]

    if st.session_state["flt_region"] not in region_options:
        st.session_state["flt_region"] = "All"
    if st.session_state["flt_category"] not in category_options:
        st.session_state["flt_category"] = "All"
    if st.session_state["flt_segment"] not in segment_options:
        st.session_state["flt_segment"] = "All"

    region = st.selectbox("Region", region_options, key="flt_region")
    category = st.selectbox("Category", category_options, key="flt_category")

    sub_source = orders if category == "All" else orders.loc[orders["Category"] == category]
    sub_options = ["All", *sorted(sub_source["Sub-Category"].unique())]
    if st.session_state["flt_sub_category"] not in sub_options:
        st.session_state["flt_sub_category"] = "All"
    sub_category = st.selectbox("Sub-category", sub_options, key="flt_sub_category")
    segment = st.selectbox("Customer segment", segment_options, key="flt_segment")

    st.space("small")
    st.markdown("**Forecast settings**")
    horizon = st.select_slider(
        "Forecast horizon",
        options=[3, 6, 12, 18, 24],
        format_func=lambda m: f"{m} months",
        key="flt_horizon",
    )
    model_choice = st.selectbox(
        "Forecast model",
        [AUTO_MODEL_LABEL, *MODEL_REGISTRY.keys()],
        key="flt_model_choice",
        help="Auto chooses the model with the lowest holdout WAPE for your current slice.",
    )
    st.button(
        "Reset filters",
        on_click=reset_filters,
        icon=":material/restart_alt:",
        width="stretch",
    )

# Main header
with st.container(border=True):
    st.badge("SALES INTELLIGENCE", icon=":material/insights:", color="violet")
    st.title("Superstore sales & demand forecast", anchor=False)
    st.caption(
        "Understand demand, explore seasonality, and turn forecasts into practical "
        "inventory, cash flow, and staffing decisions."
    )
    st.caption(f"Data source: `{source_label}`")

try:
    filtered_orders, monthly_sales, missing_months = aggregate_monthly_sales(
        orders,
        region=region,
        category=category,
        segment=segment,
        sub_category=sub_category,
    )
    result = get_forecast(monthly_sales, horizon)
except ValueError as error:
    st.warning(str(error), title="Not enough data for this filter combination")
    st.stop()

active_model = result.selected_model if model_choice == AUTO_MODEL_LABEL else model_choice

filter_parts = [
    f"Region: **{region}**",
    f"Category: **{category}**",
    f"Sub-category: **{sub_category}**" if sub_category != "All" else None,
    f"Segment: **{segment}**",
    f"**{len(filtered_orders):,}** orders",
    f"History: **{monthly_sales.index.min():%b %Y} – {monthly_sales.index.max():%b %Y}**",
]
st.caption(" · ".join(p for p in filter_parts if p))

active_view = st.segmented_control(
    "Dashboard view",
    VIEW_OPTIONS,
    default="Forecast",
    required=True,
    label_visibility="collapsed",
    key="active_dashboard_view",
)

if active_view == "Forecast":
    render_forecast_view(filtered_orders, monthly_sales, result, active_model, horizon)
elif active_view == "Trends & seasonality":
    render_trends_view(filtered_orders, monthly_sales, result)
elif active_view == "Business planning":
    render_planning_view(filtered_orders, monthly_sales, result, active_model)
elif active_view == "Model performance":
    render_model_performance_view(result, active_model, missing_months)
else:
    render_data_explorer_view(filtered_orders, report, missing_months)

st.caption(
    "Note: Forecast target is sales revenue (USD). Use planning ranges alongside real-time "
    "orders, promotions, and supplier lead times before placing large purchases."
)
