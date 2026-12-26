# Superstore Sales & Demand Forecasting Dashboard

**Future Interns — Machine Learning Task 1 (2026)**  
An interactive, business-friendly Streamlit application that cleans historical sales data, engineers time-based features, compares multiple forecasting models on a chronological holdout, and turns predictions into practical **inventory, cash flow, staffing, and margin planning** insights.

---

## Key Features

1. **Data Cleaning & Quality Audit**
   - Loads `dataset/Sample - Superstore.csv` by default (with automatic encoding fallback: `cp1252`, `utf-8-sig`, `utf-8`, `latin1`).
   - Optionally lets you upload any Superstore-style CSV (`Order Date`, `Sales`, `Region`, `Category`, `Segment`).
   - Audits duplicates, invalid dates, missing/non-positive sales, missing numeric details, and fills missing calendar months with `$0` sales so seasonality stays aligned.

2. **Time-Based Feature Engineering**
   - Builds trend index, year, month, quarter, Q4 peak indicator, cyclic seasonality (`sin`/`cos`), lagged sales (`lag_1`, `lag_3`, `lag_12`), and rolling averages (`rolling_3`, `rolling_6`) without future data leakage.
   - Displays seasonality index (Jan–Dec), year-over-year monthly comparisons, quarterly sales vs. profit, and weekday order demand.

3. **Multi-Model Forecasting & Chronological Holdout Evaluation**
   - Compares four interpretable forecasting approaches on the latest 12-month holdout:
     - **Seasonal naive (last year)**
     - **Ridge regression** (linear trend + harmonic seasonality)
     - **Trend + seasonal index** (classic retail decomposition)
     - **Random Forest** (lag + calendar ML model)
   - Evaluates **MAE**, **RMSE**, **WAPE**, **sMAPE**, and **Average Bias**, automatically choosing the lowest-WAPE model (or letting you switch models manually).

4. **Business-Friendly Visualizations & Planning Playbook**
   - Interactive Apache ECharts fan chart with historical sales, holdout check, future forecast, shaded 80th-percentile planning range, and zoom slider.
   - Plain-English executive summary and dynamic planning cards for **inventory**, **cash flow**, **staffing**, and **margin/discount risk**.
   - **What-if demand scenario simulator** to test upside/downside demand shifts and safety-stock buffers.
   - Downloadable CSV exports for both monthly forecasts and filtered order details.
   - Built-in light/dark theme toggle via `.streamlit/config.toml`.

---

## Project Structure

```text
FUTURE_ML_01/
├── .streamlit/
│   └── config.toml                # Dual light/dark BI dashboard theme
├── dataset/
│   └── Sample - Superstore.csv    # Historical Superstore dataset
├── notebooks/
│   └── 01_data_understanding.ipynb
├── outputs/                       # Notebook-generated charts & forecast CSV
├── app.py                         # Interactive Streamlit web dashboard
├── forecasting.py                 # Cleaning, features, ML models & analytics
├── requirements.txt
└── README.md
```

---

## How to Run Locally

Using the existing virtual environment in PowerShell:

```powershell
cd "C:\Users\PURNADOKALA\OneDrive\Desktop\FUTURE_ML_01"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or activate the virtual environment first:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the URL printed in your terminal (typically `http://localhost:8501`).

---

## How Businesses Use These Forecasts

- **Inventory planning:** Pre-order faster-moving stock 4–6 weeks ahead of peak months (such as November/December) and trim purchases ahead of slower months (such as February) to reduce stockouts and overstock costs.
- **Cash flow management:** Anchor fixed operating budgets to the *Planning low* range while preparing working-capital reserves before low-revenue periods.
- **Staffing & operations:** Scale warehouse, fulfillment, and support capacity around Q4 surges and high-volume weekdays instead of maintaining peak headcount year-round.
- **Margin protection:** Pair revenue forecasts with sub-category profitability and discount metrics so growth efforts focus on profitable lines rather than heavily discounted loss-makers.
