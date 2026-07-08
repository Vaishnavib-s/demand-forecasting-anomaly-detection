import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FORECAST_PATH = os.path.join(BASE_DIR, "..", "outputs", "weekly_forecasts.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "outputs", "anomaly_report.csv")

def load_forecasts():
    df = pd.read_csv(FORECAST_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df

def compute_residuals(df):
    df["residual"] = df["Weekly_Sales"] - df["prediction"]
    df["abs_residual"] = df["residual"].abs()
    return df

def detect_anomalies(df):
    threshold = df["abs_residual"].mean() + 3 * df["abs_residual"].std()
    df["is_anomaly"] = df["abs_residual"] > threshold
    return df

def save_results(df):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Anomaly report saved to {OUTPUT_PATH}")
    
def main():
    df = load_forecasts()
    df = compute_residuals(df)
    save_results(df)


if __name__ == "__main__":
    main()