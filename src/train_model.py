# src/train_model.py

import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

# Absolute path to src/
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "..", "data", "processed", "store_level_features.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "..", "models", "random_forest_model.joblib"
)

# Target and features
TARGET = "Weekly_Sales"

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
    "roll_mean_8",
]
#load
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df
#split data
def time_split(df, split_ratio=0.8):
    split_date = df["Date"].quantile(split_ratio)
    train_df = df[df["Date"] <= split_date]
    return train_df
#train
def train_model(train_df):
    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    return model

def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    
def main():
    df = load_data()
    train_df = time_split(df)
    model = train_model(train_df)
    save_model(model)


if __name__ == "__main__":
    main()