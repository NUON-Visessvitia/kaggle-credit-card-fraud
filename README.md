# Credit Card Fraud Detection: Kaggle Playground S6E11

Predicting which card transactions are fraud for the [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) competition. Scored by **ROC-AUC**.

This repo walks through the work in three steps: exploring the data, a first model, and an improved second model. It also has a clean, reusable version of the final pipeline.

## What the data shows

699,960 training transactions with 24 input columns and no missing values. Only **1.7%** are fraud, so accuracy is a misleading score: always guessing "not fraud" gets 98.3%. Full walkthrough in [00_eda.ipynb](notebooks/00_eda.ipynb).

**Failed CVV entries are the strongest single signal.** The fraud rate is 0.9% with no retries, 8.8% with one and 41.7% with two.

**Risk flags stack up fast.** There are six yes/no warning flags, such as VPN use, IP country mismatch and billing/shipping mismatch. A transaction with none of them is fraud 0.7% of the time. With three, it's 52%.

![Fraud rate by number of risk flags](images/eda_risk_flags.png)

**Some text columns matter a lot, and Attempt 1 never used them.** Gift card, crypto and gaming merchants have 3 to 4 times the average fraud rate. Transactions with no authentication have 13 times the fraud rate of biometric ones.

![Fraud rate by merchant category and authentication method](images/eda_categories.png)

**Merchant risk, velocity and customer age rise steadily with fraud. Time of day, distance from home and account balance don't change it at all.** I expected late-night fraud. The data shows none.

![Fraud rate across each numeric column's range](images/eda_numeric_deciles.png)

The test set matches the training set closely: every column average is within 1%, and the category mix is the same. So the validation score is a good guide to the leaderboard score.

## Progress

| | Attempt 1 | Attempt 2 |
|---|---|---|
| **Public score (ROC-AUC)** | 0.93117 | **0.94746** |
| Validation ROC-AUC | 0.9304 | **0.9475** |
| Validation PR-AUC | 0.4455 | **0.5167** |
| Features used | 11 hand-picked numeric | All 24 (incl. 5 text columns) |
| Models tried | Random Forest, Logistic Regression, XGBoost | XGBoost |
| Tree depth / count | 6 / 500 fixed | 3 / 1,021 (early stopping) |
| Class weighting | `scale_pos_weight = √ratio` | None |
| Notebook | [01_attempt1_baseline](notebooks/01_attempt1_baseline.ipynb) | [02_attempt2_all_features](notebooks/02_attempt2_all_features.ipynb) |

Public scores come from the Kaggle runs linked in each notebook. The validation numbers come from the notebooks in this repo, which were re-run locally with XGBoost 3.4. Library versions move them by about 0.001.

### Attempt 1: baseline (0.93117)
- Picked features from a correlation heatmap, before doing a proper exploration.
- Compared three models. XGBoost won on PR-AUC (0.4455 vs 0.4243 for Logistic Regression and 0.4088 for Random Forest).
- **Lesson:** accuracy (96.8%) looked great but meant little. Always guessing "not fraud" gets 98.3%.

### Attempt 2: all features (0.94746)
- **Found the bug:** `df.corr(numeric_only=True)` silently skipped text columns, so strong signals like `auth_method` were never considered.
- Gave XGBoost all 24 columns, marked text columns as `category` (no one-hot encoding needed).
- Used smaller trees (`max_depth=3`) with early stopping to pick the tree count.
- Removed class weights: they don't help ROC-AUC and pushed the average predicted fraud rate to about 6% when the real rate is 1.7%. Now 1.66%.
- **Tried and didn't help:** engineered features (amount/balance ratio, log amount, night flag, risk-flag counts), deeper trees, slower learning rate, extra regularization. All within ±0.002 AUC.

### Next ideas
- K-fold cross-validation and averaging fold models
- Blending XGBoost with LightGBM / CatBoost
- Customer-level history features, if the data allows

## Project structure

```
kaggle-credit-card-fraud/
├── notebooks/
│   ├── 00_eda.ipynb                     # exploring the data
│   ├── 01_attempt1_baseline.ipynb       # first try: 3 models
│   └── 02_attempt2_all_features.ipynb   # diagnosis + improved model
├── src/fraud_model/                     # attempt 2 as a reusable package
│   ├── config.py      # paths, columns, model settings
│   ├── data.py        # load CSVs
│   ├── features.py    # pick columns, mark text as categories
│   ├── model.py       # split, train, early stopping
│   ├── evaluate.py    # ROC-AUC / PR-AUC, submission checks
│   └── plots.py       # charts
├── scripts/train.py   # runs the whole pipeline end to end
├── tests/             # quick unit tests
├── images/            # charts used in this README (made by 00_eda.ipynb)
├── data/              # put the Kaggle CSVs here (not committed)
├── outputs/           # submission, model, metrics, figures (not committed)
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/NUON-Visessvitia/kaggle-credit-card-fraud.git
cd kaggle-credit-card-fraud
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On a Mac, XGBoost also needs OpenMP: `brew install libomp`.

1. Download the data into `data/` (see [data/README.md](data/README.md)).
2. Run the pipeline:

```bash
python scripts/train.py
```

This trains the old and new models, prints a comparison, retrains on all rows, and writes to `outputs/`:
`submission.csv`, `model.json`, `metrics.json` and `figures/`.
Add `--skip-baseline` to train only the new model.

3. Or open the notebooks in `notebooks/` in order (00, 01, 02) to follow the full story step by step.

Run the tests with `pytest`.

## Tech
Python · pandas · scikit-learn · XGBoost · matplotlib

## Author
Nuon Visessvitia (Tia): Information Systems & Data Analytics, American University of Phnom Penh · [Kaggle](https://www.kaggle.com/nuonvisessvitia)
