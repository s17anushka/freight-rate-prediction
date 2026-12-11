import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from baseline import scores
from clean import load_clean_data

FEATURES = [
    "distance", "weight", "equipment", "market_index", "day_of_week",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "weight_was_negative", "weight_was_missing",
]


def add_features(df):
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["equipment"] = pd.Categorical(df["equipment"], ["Dry Van", "Flatbed", "Reefer"])
    return df


def train_model(df, features):
    df = df[~df["is_outlier"]]
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=1500, learning_rate=0.03,
        max_leaf_nodes=31, min_samples_leaf=40, early_stopping=False,
        categorical_features="from_dtype", random_state=42,
    )
    # The model learns price per mile
    model.fit(df[features], df["posted_rate"] / df["distance"])
    return model


def predict(model, df, features):
    return model.predict(df[features]) * df["distance"]


if __name__ == "__main__":
    train, _ = load_clean_data()
    train = add_features(train)

    # Three "learn from the past, test on the next two months" rounds
    rounds = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
    options = {"Model": FEATURES, "With quote": FEATURES + ["quote_signal"]}

    for start, end in rounds:
        past = train[train["date"] < start]
        test = train[(train["date"] >= start) & (train["date"] < end)]
        print(f"\nTest period: {start} up to {end}")

        usable = past[~past["is_outlier"]]
        rpm = (usable["posted_rate"] / usable["distance"]).groupby(usable["equipment"], observed=True).median()
        scores("Baseline", test["posted_rate"], test["equipment"].map(rpm).astype(float) * test["distance"])

        for name, features in options.items():
            model = train_model(past, features)
            scores(name, test["posted_rate"], predict(model, test, features))