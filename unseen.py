import numpy as np
import pandas as pd

from clean import load_clean_data
from model import FEATURES, add_features, predict, train_model

train, _ = load_clean_data()
train = add_features(train)
past = train[train["date"] < "2025-09-01"]
test = train[train["date"] >= "2025-09-01"]

cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
np.random.default_rng(42).shuffle(cities)

full_model = train_model(past, FEATURES)  # has seen every city
results = []

# Hide 8 cities at a time (validation.csv has 8 new cities)
for i in range(8):
    hidden = cities[i * 8:(i + 1) * 8]
    learn = past[~(past["pickup"].isin(hidden) | past["delivery"].isin(hidden))]
    check = test[(test["pickup"].isin(hidden) | test["delivery"].isin(hidden)) & ~test["is_outlier"]]

    blind_model = train_model(learn, FEATURES)
    seen = np.abs(predict(full_model, check, FEATURES) - check["posted_rate"])
    unseen = np.abs(predict(blind_model, check, FEATURES) - check["posted_rate"])
    results.append(pd.DataFrame({"seen": seen, "unseen": unseen}))
    print(f"Group {i + 1}: {len(check):5d} loads | seen ${seen.mean():,.0f} | unseen ${unseen.mean():,.0f}")

results = pd.concat(results)
print(f"\nOverall MAE: city seen ${results['seen'].mean():,.0f} | city unseen ${results['unseen'].mean():,.0f}")