import pandas as pd

train = pd.read_csv("data/train_test.csv")
val = pd.read_csv("data/validation.csv")

for name, df in [("TRAIN", train), ("VALIDATION", val)]:
    print(f"\n===== {name} =====")
    print("Shape:", df.shape)
    print("Dates:", df["date"].min(), "to", df["date"].max())
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])
    print("Negative weights:", (df["weight"] < 0).sum())

train["rate_per_mile"] = train["posted_rate"] / train["distance"]
print("\nPrice per mile:\n", train["rate_per_mile"].describe())