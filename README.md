# Student Performance Regression

Predicting a student's exam score from study habits and background, with **Simple Linear**,
**Multiple Linear** and **Polynomial** regression, plus a Streamlit app that shows what the
numbers mean.

**Result:** Multiple Linear Regression wins — MAE **0.416** score points, RMSE **1.521**,
R² **0.825** on a held-out 20% test set.

## The notebook

`Student_Performance_Regression_v2.ipynb` walks through the full workflow, each step explained
in plain language:

1. **Data understanding** — 6,607 students, 19 features, target `Exam_Score`.
2. **EDA** — distributions, boxplots, a correlation heatmap, scatter plots, category comparisons,
   each with a written observation.
3. **Cleaning and preprocessing** — one invalid score (101) removed, missing categorical values
   filled with the training mode, one-hot encoding, 80/20 split (`random_state=42`), numerical
   columns scaled on the training data only.
4. **Three models** — Simple Linear (Attendance only), Multiple Linear (all features),
   Polynomial (degree 2, 405 terms).
5. **Comparison** — MAE, MSE, RMSE, R², an overfitting check (train vs test R²), actual vs
   predicted plots and residuals.

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **Multiple Linear (all features)** | **0.416** | **2.314** | **1.521** | **0.825** |
| Polynomial (degree 2) | 0.632 | 2.651 | 1.628 | 0.800 |
| Simple Linear (Attendance only) | 2.067 | 8.427 | 2.903 | 0.363 |

**Why:** `Attendance` (r = 0.58) and `Hours_Studied` (r = 0.45) carry most of the signal. The 405
polynomial terms did not help (train R² 0.730 vs test R² 0.800), a textbook overfitting signal.

## The app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The story told in charts, with the metric names kept exactly as in the notebook:
a correlation bar, an interactive scatter with the fitted line, category averages, the
three-model comparison with a metric switch, the overfitting check, actual vs predicted, and
residuals. Every number is recomputed from the CSV by `modeling.py`, which mirrors the notebook
cell for cell, so nothing is hard-coded.

**Live app:** <https://rahma-student-performance.streamlit.app>

Deploy your own: <https://share.streamlit.io> → New app → this repo, branch `main`, main file
`app.py`.

## Data

`StudentPerformanceFactors.csv` (about 640 KB) is committed so the deployed app works without
extra setup. Source: [Kaggle — Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors).
`download_data.py` prints the download steps.

## Structure

```
├── app.py                                  # Streamlit app
├── modeling.py                             # the notebook pipeline, shared by the app
├── theme.py                                # colours, CSS, chart styling
├── Student_Performance_Regression_v2.ipynb # the analysis
├── StudentPerformanceFactors.csv
├── download_data.py
├── requirements.txt
└── .streamlit/config.toml
```
