# Demand Forecasting & Anomaly Detection Pipeline

## Overview

This project builds an end-to-end machine learning pipeline to forecast weekly retail sales and detect anomalous demand patterns using historical sales data. The workflow includes data preprocessing, exploratory data analysis, feature engineering, baseline forecasting, machine learning, and anomaly detection.

The objective is to improve demand forecasting accuracy while identifying unusual sales spikes and drops that can support inventory planning and business decision-making.

---

## Problem Statement

Retail businesses need accurate sales forecasts to optimize inventory and avoid stockouts or overstocking. Traditional forecasting methods often struggle to capture changing demand patterns.

This project aims to:

- Forecast weekly retail sales
- Compare machine learning performance against baseline forecasting methods
- Detect unexpected demand anomalies using prediction residuals

---

## Dataset

**Dataset:** Walmart Recruiting - Store Sales Forecasting (Kaggle)

Files used:

- train.csv
- stores.csv
- features.csv

---

## Feature Engineering

Time-series features were created to improve forecasting performance.

Features include:

- Lag features (previous sales history)
- Rolling mean features
- Calendar-based information
- Holiday indicators
- Store characteristics

---

## Models

### Baseline Models

- Naive Lag Forecast
- Rolling Mean Forecast

### Machine Learning Model

- Random Forest Regressor

---

## Results

| Model | MAE | RMSE |
|------|------:|------:|
| Naive Lag | 50,361 | 75,313 |
| Rolling Mean | 49,028 | 70,156 |
| Random Forest | **42,779** | **61,861** |

The Random Forest model achieved approximately **12–15% lower MAE** than the baseline forecasting approaches.

---

## Anomaly Detection

Forecast residuals (Actual − Predicted Sales) are used to identify unusual demand spikes and drops.

Large residual values are flagged as anomalies for further investigation.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Jupyter Notebook

---

## Future Improvements

- Error analysis across stores and holiday periods
- Business decision-support layer
- Interactive Streamlit dashboard
- Hyperparameter tuning
- Store segmentation and demand clustering
