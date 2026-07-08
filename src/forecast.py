import os
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "..", "data", "processed", "store_level_features.csv")
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "random_forest_model.joblib")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "outputs", "weekly_forecasts.csv")

def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df

def load_model():
    model = joblib.load(MODEL_PATH)
    return model

FEATURES = [
    "week",
    "month",
    "year",
    "IsHoliday",
    "Size",
    "lag_1",
    "lag_2",
    "lag_4",
    "roll_mean_4",
    "roll_mean_8"
]

def generate_forecasts(df, model):
    X = df[FEATURES]
    df["prediction"] = model.predict(X)
    return df

def save_forecasts(df):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Forecasts saved to {OUTPUT_PATH}")
    
def main():
    df = load_data()
    model = load_model()
    df = generate_forecasts(df, model)
    save_forecasts(df)


if __name__ == "__main__":
    main()