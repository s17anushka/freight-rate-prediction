import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clean import load_clean_data
from model import FEATURES, add_features, predict, train_model

train, _ = load_clean_data()
train = add_features(train)
train["rpm"] = train["posted_rate"] / train["distance"]

# ---------- Error analysis on September and October ----------
past = train[train["date"] < "2025-09-01"]
test = train[train["date"] >= "2025-09-01"].copy()
model = train_model(past, FEATURES)
test["error"] = np.abs(predict(model, test, FEATURES) - test["posted_rate"])


def report(title, group):
    table = test.groupby(group, observed=True)["error"].agg(["count", "mean", "median"])
    print(f"\n{title}\n{table.round(0).to_string()}")


report("Unusual price?", np.where(test["is_outlier"], "unusual", "normal"))
report("Equipment", "equipment")
report("Distance (miles)", pd.cut(test["distance"], [0, 500, 1000, 2000, 5000],
                                  labels=["under 500", "500-1000", "1000-2000", "over 2000"]))

# ---------- Charts ----------
os.makedirs("figures", exist_ok=True)


def save(name, title, xlabel, ylabel):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=160)
    plt.close()


plt.figure(figsize=(8, 4.5))
for flag, color, label in [(False, "#064A56", "normal"), (True, "#E4572E", "unusual")]:
    part = train[train["is_outlier"] == flag]
    plt.scatter(part["distance"], part["posted_rate"], s=4, alpha=0.3, color=color, label=label)
plt.legend()
save("price_vs_distance", "Price rises with distance", "Distance (miles)", "Posted rate ($)")

month = train["date"].dt.strftime("%b")
corr = pd.Series({m: g["quote_signal"].corr(g["rpm"])
                  for m, g in train[~train["is_outlier"]].groupby(month, sort=False)})
order = pd.date_range("2025-01-01", periods=10, freq="MS").strftime("%b")
corr = corr.reindex(order)
plt.figure(figsize=(8, 4))
plt.bar(corr.index, corr, color=np.where(corr >= 0, "#064A56", "#E4572E"))
plt.axhline(0, color="black", linewidth=0.8)
save("quote_signal_by_month", "quote_signal flips direction between months", "Month (2025)",
     "Correlation with price per mile")