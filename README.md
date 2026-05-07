# End-to-End Time Series Forecasting System with REST API

## Objective

Build a production-ready forecasting system that:

* Trains multiple forecasting algorithms
* Compares and selects the best model
* Forecasts next 8 weeks of sales
* Exposes predictions using REST API
* Follows real backend service architecture

---

# Problem Statement

Forecast the next 8 weeks of sales for each state using historical sales data.

The system handles:

* Missing dates / missing values
* Trend and seasonality
* Automatic model selection
* REST API-based prediction serving

---

# Dataset

Dataset Columns:

| Column   | Description      |
| -------- | ---------------- |
| State    | State name       |
| Date     | Sales date       |
| Total    | Sales amount     |
| Category | Product category |

Dataset preprocessing includes:

* Date conversion
* Numeric conversion of sales values
* Weekly aggregation
* Missing value handling

---

# Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Statsmodels
* Prophet
* TensorFlow / Keras
* FastAPI
* Uvicorn
* Joblib

---

# Folder Structure

```text
forecasting-system/
│
├── app/
│   ├── api/
│   │   └── routes.py
│   │
│   ├── models/
│   │   ├── arima_model.py
│   │   ├── prophet_model.py
│   │   ├── xgboost_model.py
│   │   └── lstm_model.py
│   │
│   ├── services/
│   │   ├── preprocessing.py
│   │   ├── feature_engineering.py
│   │   ├── evaluator.py
│   │   ├── trainer.py
│   │   └── forecast_service.py
│   │
│   ├── saved_models/
│   │
│   └── main.py
│
├── data/
│   └── Forecasting Case- Study.xlsx
│
├── outputs/
│   ├── forecasts/
│   └── metrics/
│
├── requirements.txt
├── train.py
└── README.md
```

---

# Data Preprocessing

The preprocessing pipeline performs:

1. Reading Excel dataset
2. Converting Date column to datetime
3. Cleaning Total sales column
4. Weekly sales aggregation by state
5. Missing value handling

Example:

```python
weekly_df = (
    df.groupby(['State', pd.Grouper(key='Date', freq='W')])['Total']
      .sum()
      .reset_index()
)
```

---

# Feature Engineering

The following features are created:

## Lag Features

* lag_1
* lag_7
* lag_30

## Rolling Features

* rolling_mean_4
* rolling_std_4

## Date Features

* month
* week
* quarter

These features help capture:

* Trend
* Seasonality
* Historical dependencies

---

# Models Implemented

## 1. SARIMA

Used for statistical time-series forecasting with seasonality.

## 2. Prophet

Handles trend and seasonality automatically.

## 3. XGBoost

Uses engineered lag and rolling features.

## 4. LSTM

Deep learning sequential forecasting model.

---

# Model Evaluation

Models are evaluated using:

| Metric | Description                    |
| ------ | ------------------------------ |
| MAE    | Mean Absolute Error            |
| RMSE   | Root Mean Squared Error        |
| MAPE   | Mean Absolute Percentage Error |

Best model is selected automatically using RMSE.

---

# Forecasting Logic

The best-performing model for each state is selected.

The system forecasts the next 8 weeks of sales.

Forecast files are generated inside:

```text
outputs/forecasts/
```

Example:

```text
Texas_forecast.csv
California_forecast.csv
```

---

# REST API

The project exposes forecasting predictions using FastAPI.

## Run API

```bash
uvicorn app.main:app --reload
```

---

# Swagger Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

---

# API Endpoint

## Get Forecast

```text
GET /forecast/{state}
```

Example:

```text
/forecast/Texas
```

---

# Example API Response

```json
{
  "state": "Texas",
  "forecast": [
    {
      "Date": "2026-06-01",
      "Predicted_Sales": 456789123
    },
    {
      "Date": "2026-06-08",
      "Predicted_Sales": 467890111
    }
  ]
}
```

---

# Installation

## Step 1 — Create Virtual Environment

```bash
python -m venv venv
```

## Step 2 — Activate Environment

### Windows

```bash
venv\Scripts\activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Training Pipeline

```bash
python train.py
```

This will:

* Train all models
* Evaluate models
* Select best model
* Save trained models
* Generate forecasts

---

# Run API Server

```bash
uvicorn app.main:app --reload
```

---

# Outputs Generated

## Saved Models

```text
app/saved_models/
```

## Forecast CSV Files

```text
outputs/forecasts/
```

## Model Metrics

```text
outputs/metrics/model_results.csv
```

---

# Key Highlights

* End-to-end production-style pipeline
* Multiple forecasting algorithms
* Automatic best model selection
* State-wise forecasting
* Time-series feature engineering
* REST API integration
* Modular backend architecture

---

# Future Improvements

* Docker deployment
* Cloud deployment
* CI/CD integration
* Real-time retraining
* Dashboard visualization
* Advanced hyperparameter tuning

---

# Conclusion

This project demonstrates a complete production-ready time series forecasting system capable of:

* Training multiple ML/DL forecasting models
* Comparing model performance
* Forecasting future sales
* Serving predictions through REST APIs
* Following scalable backend architecture
