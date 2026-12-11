<div align="center">

# 🚚 Freight Rate Prediction

### Forecasting truck load prices with time-aware machine learning

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

**48,000** training loads &nbsp;•&nbsp; **12,000** predictions &nbsp;•&nbsp; **$132** average error

[Overview](#-overview) • [Results](#-results) • [Insights](#-key-insights) • [Approach](#-approach) • [Quick Start](#-quick-start)

</div>

---

## 📌 Overview

Predicts the posted rate of truck loads for **November and December 2025**, using labelled loads from **January to October 2025**.

## 🏆 Results

Mean absolute error on date-based test periods (lower is better):

| Test period | Baseline | Final model |
|:--|--:|--:|
| May – Jun | $206 | **$114** |
| Jul – Aug | $223 | **$107** |
| Sep – Oct | $229 | **$174** |
| **Average** | **$219** | **$132** |

## 🔍 Key insights

### Price follows distance, with unusual bands

<p align="center"><img src="figures/price_vs_distance.png" width="80%" alt="Price vs distance"></p>

Unusual prices are only 137 of 9,523 September–October loads, but account for about 30% of total error.

### `quote_signal` is unreliable

<p align="center"><img src="figures/quote_signal_by_month.png" width="80%" alt="quote_signal correlation by month"></p>

Its relationship with price reverses between months. It lowered average error slightly ($123), but not consistently, so the final model leaves it out.

### New cities are handled well

With cities hidden from training, error stayed about the same: **$120 hidden** vs **$122 seen** (unusual prices excluded).

## 🧠 Approach

| Stage | Details |
|:--|:--|
| 🧹 **Cleaning** | Negative weights made positive and flagged; missing values filled |
| 🎯 **Outliers** | Below $1 or above $5 per mile: removed from training, kept in tests |
| 🗓️ **Validation** | Three date-based rounds, each testing the following two months |
| 🌳 **Model** | `HistGradientBoostingRegressor` with absolute error loss |
| 📐 **Target** | Price per mile, multiplied by distance |
| 🧩 **Features** | Distance, weight, equipment, market index, weekday, coordinates, weight flags |

## 📈 December forecast

> Lexington → Fort Wayne • 360 miles • Dry Van • 32,000 lb

<p align="center"><img src="scorer_results/candidate_december.png" width="90%" alt="December 2025 predicted load rate"></p>

## 🚀 Quick start

Place the four provided CSV files in `data/`:
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`

```bash
python -m pip install -r requirements.txt

python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Optional analysis:

```bash
python explore.py     # data overview
python clean.py       # cleaning checks
python baseline.py    # baseline score
python model.py       # date-based validation
python unseen.py      # unseen city test
python analysis.py    # error analysis and charts
```

## 📁 Project structure

```text
freight-rate-prediction/
├── explore.py                  # Data overview
├── clean.py                    # Cleaning and outlier marking
├── baseline.py                 # Baseline and metrics
├── model.py                    # Model and validation
├── predict.py                  # Final predictions
├── unseen.py                   # Unseen city test
├── analysis.py                 # Error analysis and charts
├── score.py                    # Provided checker
├── figures/                    # Data charts
├── scorer_results/             # December chart
├── validation_predictions.csv  # Final output
└── requirements.txt
```

## ⚠️ Limitations

- No previous December in the data, so holiday effects are unknown
- Unusual prices can't be predicted from the available features
- Model settings were chosen by hand

---

<div align="center">

**Anushka Singh** &nbsp;•&nbsp; [GitHub](https://github.com/s17anushka) &nbsp;•&nbsp; [LinkedIn](https://linkedin.com/in/anushka-s-640662291)

</div>