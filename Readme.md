# Freight Rate Prediction

Predicts the posted rate of truck loads for November and December 2025, using loads from January to October 2025.

## Setup
Place the four provided CSV files in `data/`, named `train_test.csv`, `validation.csv`,
`validation_predictions_template.csv` and `december_chart_inputs.csv`.

```bash
python -m pip install -r requirements.txt
```

## Run
```bash
python explore.py    # data overview
python clean.py      # cleaning checks
python baseline.py   # baseline score
python model.py      # date-based validation
python predict.py    # final predictions
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Approach
- **Cleaning:** negative weights made positive and flagged; missing weight and market_index filled.
- **Outliers:** below $1 or above $5 per mile, removed from training but kept in test periods.
- **Validation:** three date-based rounds, each testing on the following two months.
- **Model:** gradient boosted trees predicting price per mile (scikit-learn HistGradientBoostingRegressor).

## Results (average of three rounds)
| Model | MAE |
|---|---|
| Baseline | $219 |
| Final model | $132 |