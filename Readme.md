<div align="center">

# 🚚 Freight Rate Prediction

**Predicting truck load prices for November and December 2025**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

</div>

---

## 📊 Results

Mean absolute error across three date-based test rounds (lower is better):

| Test months | Baseline | Final model |
|:--|--:|--:|
| May–Jun | $206 | **$114** |
| Jul–Aug | $223 | **$107** |
| Sep–Oct | $229 | **$174** |
| **Average** | $219 | **$132** |

## 📈 December forecast

Lexington → Fort Wayne · 360 miles · Dry Van · 32,000 lb

![December predictions](scorer_results/candidate_december.png)

## 🧠 Approach

| Step | What I did |
|:--|:--|
| 🧹 Cleaning | Made negative weights positive and flagged them; filled missing values |
| 🎯 Outliers | Removed rates below $1 or above $5 per mile from training, kept them in tests |
| 🗓️ Validation | Split by date, always testing on the two months that follow |
| 🌳 Model | Gradient boosted trees predicting price per mile |
| ⚠️ Left out | `quote_signal`: its relationship with price flips between months |

## 🚀 Run it

Place the four provided CSV files in `data/`, named `train_test.csv`, `validation.csv`,
`validation_predictions_template.csv` and `december_chart_inputs.csv`.

```bash
python -m pip install -r requirements.txt
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python unseen.py     # unseen city test
python analysis.py   # error analysis and charts
```

## 📁 Project structure

| File | Purpose |
|:--|:--|
| `explore.py` | Data overview |
| `clean.py` | Cleaning and outlier marking |
| `baseline.py` | Baseline and scoring |
| `model.py` | Model and date-based validation |
| `predict.py` | Final predictions and December inputs |
| `score.py` | Provided checker and chart |