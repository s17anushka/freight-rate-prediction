import pandas as pd


def clean(df, weight_medians, market_median):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 1. Negative weight: keep a flag, then make it positive
    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight"] = df["weight"].abs()

    # 2. Missing weight: use the typical weight for that equipment
    df["weight_was_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].fillna(df["equipment"].map(weight_medians))

    # 3. Missing market_index: use the typical value for that day
    daily = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(daily).fillna(market_median)

    return df


def load_clean_data():
    train = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")

    # Fill values are learned from training data only
    weight_medians = train["weight"].abs().groupby(train["equipment"]).median()
    market_median = train["market_index"].median()

    train = clean(train, weight_medians, market_median)
    val = clean(val, weight_medians, market_median)

    # 4. Mark unusual prices (training only, since validation has no price)
    rpm = train["posted_rate"] / train["distance"]
    train["is_outlier"] = (rpm < 1) | (rpm > 5)

    return train, val


if __name__ == "__main__":
    train, val = load_clean_data()
    for name, df in [("TRAIN", train), ("VALIDATION", val)]:
        print(f"\n{name}: {df.shape}")
        print("Missing weight:", df["weight"].isna().sum())
        print("Missing market_index:", df["market_index"].isna().sum())
        print("Negative weights:", (df["weight"] < 0).sum())
    print("\nOutliers in training:", train["is_outlier"].sum())