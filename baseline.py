import numpy as np
from clean import load_clean_data


def scores(name, actual, predicted):
    error = np.abs(actual - predicted)
    mae = error.mean()
    rmse = np.sqrt((error ** 2).mean())
    mdape = (error / actual).median() * 100
    print(f"{name:10s} MAE ${mae:,.0f} | RMSE ${rmse:,.0f} | Median error {mdape:.1f}%")


def split_by_date(df):
    learn = df[(df["date"] < "2025-09-01") & ~df["is_outlier"]]
    test = df[df["date"] >= "2025-09-01"]  # outliers stay in the test
    return learn, test


if __name__ == "__main__":
    train, _ = load_clean_data()
    learn, test = split_by_date(train)
    print("Learning rows:", len(learn), "| Test rows:", len(test))

    # Baseline: typical price per mile for the equipment type x distance
    rpm = (learn["posted_rate"] / learn["distance"]).groupby(learn["equipment"]).median()
    prediction = test["equipment"].map(rpm) * test["distance"]

    scores("Baseline", test["posted_rate"], prediction)