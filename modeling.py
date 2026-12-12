"""Training pipeline for the student performance regression.

Every step mirrors the notebook cell for cell, so the numbers the app shows are
exactly the numbers the notebook prints. Nothing here re-interprets or
"improves" the original analysis.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))

STUDENTS_CSV = "StudentPerformanceFactors.csv"




def data_path(filename: str) -> str | None:
    """Find a data file next to the app, in ./data, or in the downloads folder."""
    for candidate in (
        os.path.join(HERE, filename),
        os.path.join(HERE, "data", filename),
        os.path.join("/downloads", filename),
    ):
        if os.path.exists(candidate):
            return candidate
    return None


# --------------------------------------------------------------------------
# Project 2: student performance (3 regressions)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def students_results() -> dict:
    path = data_path(STUDENTS_CSV)
    if path is None:
        raise FileNotFoundError(STUDENTS_CSV)

    df = pd.read_csv(path)
    rows_raw = len(df)
    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()

    numerical_features = df.select_dtypes(include="number").columns.drop("Exam_Score").tolist()
    categorical_features = df.select_dtypes(exclude="number").columns.tolist()
    target_column = "Exam_Score"

    invalid_scores = int((df[target_column] > 100).sum())
    df = df[df[target_column] <= 100].reset_index(drop=True)

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train = X_train.copy()
    X_test = X_test.copy()

    for column in categorical_features:
        most_common = X_train[column].mode()[0]
        X_train[column] = X_train[column].fillna(most_common)
        X_test[column] = X_test[column].fillna(most_common)

    for column in numerical_features:
        median_value = X_train[column].median()
        X_train[column] = X_train[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    X_train_encoded = pd.get_dummies(
        X_train, columns=categorical_features, drop_first=True, dtype=int
    )
    X_test_encoded = pd.get_dummies(
        X_test, columns=categorical_features, drop_first=True, dtype=int
    )
    X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

    scaler = StandardScaler()
    X_train_scaled = X_train_encoded.copy()
    X_test_scaled = X_test_encoded.copy()
    X_train_scaled[numerical_features] = scaler.fit_transform(
        X_train_encoded[numerical_features]
    )
    X_test_scaled[numerical_features] = scaler.transform(
        X_test_encoded[numerical_features]
    )

    def score(model, X_tr, X_te) -> dict:
        pred_train = model.predict(X_tr)
        pred = model.predict(X_te)
        return {
            "mae": float(mean_absolute_error(y_test, pred)),
            "mse": float(mean_squared_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": float(r2_score(y_test, pred)),
            "train_r2": float(r2_score(y_train, pred_train)),
            "pred": pred,
        }

    simple_feature = "Attendance"
    X_train_simple = X_train[[simple_feature]]
    X_test_simple = X_test[[simple_feature]]
    simple_model = LinearRegression().fit(X_train_simple, y_train)
    simple = score(simple_model, X_train_simple, X_test_simple)
    simple["intercept"] = float(simple_model.intercept_)
    simple["slope"] = float(simple_model.coef_[0])

    multiple_model = LinearRegression().fit(X_train_scaled, y_train)
    multiple = score(multiple_model, X_train_scaled, X_test_scaled)

    poly_features = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly_features.fit_transform(X_train_scaled)
    X_test_poly = poly_features.transform(X_test_scaled)
    poly_model = LinearRegression().fit(X_train_poly, y_train)
    poly = score(poly_model, X_train_poly, X_test_poly)

    names = {
        "simple": "Simple Linear (Attendance)",
        "multiple": "Multiple Linear (all features)",
        "poly": "Polynomial (degree 2)",
    }

    correlations = (
        df[numerical_features + [target_column]]
        .corr()[target_column]
        .drop(target_column)
        .sort_values()
    )

    category_orders = {
        "Parental_Involvement": ["Low", "Medium", "High"],
        "Access_to_Resources": ["Low", "Medium", "High"],
        "Motivation_Level": ["Low", "Medium", "High"],
        "Family_Income": ["Low", "Medium", "High"],
        "Teacher_Quality": ["Low", "Medium", "High"],
        "Peer_Influence": ["Negative", "Neutral", "Positive"],
    }
    category_means = {
        column: [
            float(df.loc[df[column] == level, target_column].mean())
            for level in levels
        ]
        for column, levels in category_orders.items()
    }

    plot_df = df[
        ["Hours_Studied", "Attendance", "Previous_Scores", "Sleep_Hours",
         "Parental_Involvement", "Access_to_Resources", "Motivation_Level",
         target_column]
    ].copy()

    return {
        "rows_raw": rows_raw,
        "rows": len(df),
        "features": X.shape[1],
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "invalid_scores": invalid_scores,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "missing_before": int(df[categorical_features].isna().sum().sum()),
        "encoded_features": int(X_train_scaled.shape[1]),
        "poly_features": int(X_train_poly.shape[1]),
        "names": names,
        "simple": simple,
        "multiple": multiple,
        "poly": poly,
        "correlations": correlations.to_dict(),
        "category_orders": category_orders,
        "category_means": category_means,
        "plot_df": plot_df,
        "y_test": y_test.to_numpy(),
        "simple_feature": simple_feature,
        "y_mean": float(y.mean()),
    }
