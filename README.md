# Retail Demand Forecasting Website

A full-stack educational project for forecasting product demand and supporting inventory planning.

## Features
- Responsive dashboard with product-level historical sales charts.
- CSV upload and generated demo retail dataset.
- Historical sales, promotion flags, holiday flags and optional price column.
- SARIMA time-series forecasting (with a 7-day-average fallback if model fitting fails).
- Held-out historical validation with RMSE and MAPE.
- Inventory suggestion: forecast demand plus a 15% safety-stock buffer.
- FastAPI backend and local CSV persistence.

## Requirements
- Declared runtime requirement: Python 3.10+
- Python 3.13 has been smoke-tested; this project does not currently have an automated multi-version test matrix.
- Internet is not required for the app itself. The dashboard uses system fonts with a Google Fonts enhancement; if offline, fallback fonts are used.

## Step-by-step setup (Windows / VS Code)
1. Install Python 3.10 or newer.
2. Extract `retail_demand_forecasting.zip`.
3. Open the extracted folder in VS Code.
4. Open Terminal → New Terminal.
5. Create a virtual environment:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
6. Install packages:
   ```powershell
   pip install -r requirements.txt
   ```
7. Start the backend and website:
   ```powershell
   uvicorn app:app --reload
   ```
8. Open `http://127.0.0.1:8000` in your browser.
9. Click **Load demo data**, choose a product, select 7/14/30/60/90 days and click **Run forecast**.
10. Upload your own CSV to replace the demo data.

## CSV format
Required columns: `date`, `product`, `sales`

Optional columns: `promotion`, `holiday`, `price`

Example:
```csv
date,product,sales,promotion,holiday,price
2025-01-01,Milk,80,0,1,52
2025-01-02,Milk,76,0,0,52
2025-01-03,Milk,105,1,0,49
```
`promotion` and `holiday` should be 0/1 flags. The app also accepts common aliases such as `order_date`, `product_name`, `quantity`, `units_sold`, `promo`, and `is_holiday`. If your raw file has multiple transactions for a product on one date, the backend sums sales.

## API endpoints
- `GET /api/summary` – dashboard metrics and recent daily sales.
- `GET /api/products` – product list.
- `POST /api/demo` – create sample data.
- `POST /api/upload` – upload CSV (`multipart/form-data`, field `file`).
- `POST /api/forecast` – JSON body `{"product":"Milk","horizon":14}`.
- `GET /docs` – interactive API documentation.

## How the model and evaluation work
1. Sales rows are grouped by date and product.
2. Missing calendar dates are filled using time interpolation.
3. The last 20% of observations (at least a practical test window) are held out.
4. SARIMA(1,1,1) × (1,0,1,7) is fit on the training portion and tested on the holdout.
5. RMSE is reported in sales units; MAPE is reported as a percentage. MAPE excludes zero actual-sales days to avoid division by zero.
6. The model is refit on all available history to generate the requested future horizon.
7. Recommended stock is `ceil(forecast × 1.15)` per day.

## Important modelling note
Promotion and holiday indicators are collected, validated, and displayed as demand context. The included baseline SARIMA forecast uses the sales time series and does **not** condition future predictions on planned promotion/holiday schedules. For a production-grade extension, add future promotion/holiday calendars and fit SARIMAX with exogenous regressors (or Prophet with holiday regressors). Do not present the current baseline as having quantified causal promotion effects.

## Project structure
```text
retail_demand_forecasting/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── .gitkeep
└── static/
    ├── index.html
    ├── style.css
    └── app.js
```
