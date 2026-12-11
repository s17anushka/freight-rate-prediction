import pandas as pd

from clean import load_clean_data
from model import FEATURES, add_features, predict, train_model

train, val = load_clean_data()
train, val = add_features(train), add_features(val)

# Final model: learn from all ten months
model = train_model(train, FEATURES)

# 1. Validation predictions, in the template's order
val["predicted_rate"] = predict(model, val, FEATURES).round(2)
template = pd.read_csv("data/validation_predictions_template.csv")
template["predicted_rate"] = template["load_id"].map(val.set_index("load_id")["predicted_rate"])
template.to_csv("validation_predictions.csv", index=False)
print("Saved validation_predictions.csv:", len(template), "rows")

# 2. December chart rows
december = pd.read_csv("data/december_chart_inputs.csv")
rows = december.drop(columns="predicted_rate")
rows["date"] = pd.to_datetime(rows["date"])

# Coordinates: look them up by city name
for side in ["pickup", "delivery"]:
    places = train.groupby(side)[[f"{side}_lat", f"{side}_lon"]].median()
    rows = rows.join(places, on=side)

# market_index: the typical value for that day in validation.csv
rows["market_index"] = rows["date"].map(val.groupby("date")["market_index"].median())
rows["weight_was_negative"] = 0
rows["weight_was_missing"] = 0

rows = add_features(rows)
december["predicted_rate"] = predict(model, rows, FEATURES).round(2)
december.to_csv("data/december_chart_inputs.csv", index=False)
print(december[["date", "predicted_rate"]].to_string(index=False))