"""
E-Commerce Customer Purchase Prediction Using Logistic Regression
Sapphire IQ AI/ML Internship - Project 4 | Kishore V R

Predicts whether a ShopSmart customer purchases during a session
(1 = Purchase, 0 = No Purchase) from demographics, browsing activity,
cart details and purchase history.

Pipeline: EDA -> missing-value treatment -> outlier clipping (IQR fences
fitted on train only) -> one-hot encoding -> feature scaling ->
Logistic Regression -> evaluation (Accuracy, Precision, Recall, F1,
ROC-AUC, Confusion Matrix) -> saved model + prediction helper.

Run:  pip install -r requirements.txt && python analysis.py
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import OutlierClipper

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "Ecommerce_Purchase_Prediction_DataSet.csv")
IMG = os.path.join(BASE, "images")
REP = os.path.join(BASE, "reports")
MOD = os.path.join(BASE, "models")
for d in (IMG, REP, MOD):
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 130
TARGET = "Purchase"
ID_COL = "Customer_ID"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, name), bbox_inches="tight")
    plt.close(fig)
    print("chart:", name)


def main():
    df = pd.read_csv(DATA)
    print(f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(df.dtypes.to_string())

    # ---------------- EDA ----------------
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing values:\n", missing.to_string() if len(missing) else "none")
    print("Duplicate rows:", int(df.duplicated().sum()),
          "| duplicate Customer_IDs:", int(df[ID_COL].duplicated().sum()))

    numeric = df.select_dtypes(include=[np.number]).columns.drop(TARGET).tolist()
    categorical = [c for c in df.columns if c not in numeric + [TARGET, ID_COL]]
    print("Numeric:", numeric)
    print("Categorical:", categorical)

    target_counts = df[TARGET].value_counts().sort_index()
    purchase_rate = float(df[TARGET].mean())
    print(f"Purchase rate: {purchase_rate:.2%}  counts={target_counts.to_dict()}")

    # Outlier scan (IQR rule) on raw numeric columns
    outlier_rows = []
    for c in numeric:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        outlier_rows.append({"column": c, "min": float(s.min()), "max": float(s.max()),
                             "median": float(s.median()), "outliers_iqr": n_out,
                             "outlier_pct": round(100 * n_out / len(s), 2)})
    outliers = pd.DataFrame(outlier_rows)
    outliers.to_csv(os.path.join(REP, "outlier_scan.csv"), index=False)
    print("\nOutlier scan:\n", outliers.to_string(index=False))

    # Purchase rate by categorical segment
    seg_frames = []
    for c in categorical:
        g = df.groupby(c)[TARGET].agg(["count", "mean"]).reset_index()
        g.columns = ["segment_value", "customers", "purchase_rate"]
        g.insert(0, "segment", c)
        seg_frames.append(g)
    segments = pd.concat(seg_frames, ignore_index=True)
    segments.to_csv(os.path.join(REP, "purchase_rate_by_segment.csv"), index=False)

    # Numeric means by target
    by_target = df.groupby(TARGET)[numeric].mean().T
    by_target.columns = ["mean_no_purchase", "mean_purchase"]
    by_target["diff_pct"] = (100 * (by_target["mean_purchase"] - by_target["mean_no_purchase"])
                             / by_target["mean_no_purchase"].replace(0, np.nan))
    by_target.to_csv(os.path.join(REP, "numeric_means_by_purchase.csv"))

    df.describe(include="all").T.to_csv(os.path.join(REP, "descriptive_stats.csv"))

    # ---------------- Charts ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].pie(target_counts, labels=["No Purchase (0)", "Purchase (1)"],
                autopct="%1.1f%%", colors=["#b0bec5", "#2e7d32"], startangle=90)
    axes[0].set_title("Target balance (10,000 sessions)")
    sns.countplot(data=df, x=TARGET, ax=axes[1], hue=TARGET,
                  palette=["#b0bec5", "#2e7d32"], legend=False)
    axes[1].set_title("Sessions by outcome")
    axes[1].set_xlabel("Purchase")
    save(fig, "target_balance.png")

    plot_cats = [c for c in ["Membership_Type", "Device_Type", "Traffic_Source", "Gender"]
                 if c in categorical]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, c in zip(axes.flat, plot_cats):
        g = df.groupby(c)[TARGET].mean().sort_values(ascending=False) * 100
        sns.barplot(x=g.values, y=g.index, ax=ax, hue=g.index, palette="viridis", legend=False)
        ax.set_xlabel("Purchase rate (%)")
        ax.set_title(f"Purchase rate by {c}")
        for i, v in enumerate(g.values):
            ax.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
        ax.set_xlim(0, max(g.values) * 1.18)
    save(fig, "purchase_rate_by_segment.png")

    key_numeric = [c for c in ["Session_Duration_Min", "Pages_Viewed", "Cart_Items",
                               "Cart_Value_INR", "Previous_Orders", "Discount_Percent"]
                   if c in numeric]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, c in zip(axes.flat, key_numeric):
        sns.boxplot(data=df, x=TARGET, y=c, ax=ax, hue=TARGET,
                    palette=["#b0bec5", "#2e7d32"], legend=False, showfliers=False)
        ax.set_title(c)
        ax.set_xlabel("Purchase")
    fig.suptitle("Key behaviour features by outcome (outliers hidden)", y=1.0)
    save(fig, "numeric_by_purchase.png")

    corr = df[numeric + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation heatmap (numeric features + Purchase)")
    save(fig, "correlation_heatmap.png")
    corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).rename(
        "correlation_with_purchase").to_csv(os.path.join(REP, "correlation_with_purchase.csv"))

    if len(missing):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        (100 * missing / len(df)).plot(kind="bar", ax=ax, color="#ef6c00")
        ax.set_ylabel("Missing (%)")
        ax.set_title("Missing values by column")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        save(fig, "missing_values.png")

    # ---------------- Modelling ----------------
    X = df.drop(columns=[TARGET, ID_COL])
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    print(f"\nTrain {X_train.shape}, Test {X_test.shape} (stratified 80/20)")

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", OutlierClipper(factor=1.5)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])

    # Compare plain vs class-balanced Logistic Regression with 5-fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "logistic_plain": LogisticRegression(max_iter=1000, random_state=42),
        "logistic_balanced": LogisticRegression(max_iter=1000, random_state=42,
                                                class_weight="balanced"),
    }
    cv_rows = []
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", preprocess), ("clf", clf)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
        row = {"model": name}
        for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            row[f"cv_{m}_mean"] = float(scores[f"test_{m}"].mean())
            row[f"cv_{m}_std"] = float(scores[f"test_{m}"].std())
        cv_rows.append(row)
        print(name, {k: round(v, 4) for k, v in row.items() if k.endswith("_mean")})
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(os.path.join(REP, "cross_validation.csv"), index=False)
    best_name = cv_df.loc[cv_df["cv_f1_mean"].idxmax(), "model"]
    print("Selected by CV F1:", best_name)

    model = Pipeline([("prep", preprocess), ("clf", candidates[best_name])])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "selected_model": best_name,
        "test_size": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    # Youden-J threshold as a secondary operating point
    fpr, tpr, thr = roc_curve(y_test, y_prob)
    j = int(np.argmax(tpr - fpr))
    metrics["youden_threshold"] = float(thr[j])
    y_pred_j = (y_prob >= thr[j]).astype(int)
    metrics["at_youden_threshold"] = {
        "accuracy": float(accuracy_score(y_test, y_pred_j)),
        "precision": float(precision_score(y_test, y_pred_j)),
        "recall": float(recall_score(y_test, y_pred_j)),
        "f1": float(f1_score(y_test, y_pred_j)),
    }
    print(json.dumps({k: metrics[k] for k in
                      ["accuracy", "precision", "recall", "f1", "roc_auc",
                       "confusion_matrix", "youden_threshold"]}, indent=2))
    print(classification_report(y_test, y_pred,
                                target_names=["No Purchase", "Purchase"]))

    # Feature coefficients (standardised numeric + one-hot categorical)
    ohe = model.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
    feature_names = numeric + list(ohe.get_feature_names_out(categorical))
    coefs = pd.DataFrame({"feature": feature_names,
                          "coefficient": model.named_steps["clf"].coef_[0]})
    coefs["abs_coefficient"] = coefs["coefficient"].abs()
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs = coefs.sort_values("abs_coefficient", ascending=False)
    coefs.to_csv(os.path.join(REP, "feature_coefficients.csv"), index=False)
    print("\nTop coefficients:\n", coefs.head(12).to_string(index=False))

    # Evaluation charts
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                xticklabels=["No Purchase", "Purchase"],
                yticklabels=["No Purchase", "Purchase"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set, threshold 0.50)")
    save(fig, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2e7d32", lw=2,
            label=f"Logistic Regression (AUC = {metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random (AUC = 0.500)")
    ax.scatter([fpr[j]], [tpr[j]], color="#ef6c00", zorder=5,
               label=f"Youden threshold = {thr[j]:.2f}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC curve (test set)")
    ax.legend(loc="lower right")
    save(fig, "roc_curve.png")

    top = coefs.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#2e7d32" if v > 0 else "#c62828" for v in top["coefficient"]]
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Logistic-regression coefficient (standardised features)")
    ax.set_title("Top 15 drivers of purchase probability")
    save(fig, "feature_coefficients.png")

    # Probability distribution by actual outcome
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(x=y_prob[y_test.values == 0], bins=30, color="#b0bec5",
                 label="Actual No Purchase", ax=ax, alpha=0.8)
    sns.histplot(x=y_prob[y_test.values == 1], bins=30, color="#2e7d32",
                 label="Actual Purchase", ax=ax, alpha=0.7)
    ax.axvline(0.5, color="black", ls="--", label="Threshold 0.50")
    ax.set_xlabel("Predicted purchase probability")
    ax.set_title("Predicted probability separation (test set)")
    ax.legend()
    save(fig, "probability_distribution.png")

    # ---------------- Save artifacts ----------------
    joblib.dump(model, os.path.join(MOD, "logistic_regression_pipeline.joblib"))
    # Cleaned copy: median/mode-imputed, IQR-clipped numeric values
    cleaned = df.copy()
    for c in numeric:
        s = cleaned[c].fillna(cleaned[c].median())
        q1, q3 = s.quantile([0.25, 0.75])
        cleaned[c] = s.clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    for c in categorical:
        cleaned[c] = cleaned[c].fillna(cleaned[c].mode(dropna=True).iloc[0])
    cleaned.to_csv(os.path.join(BASE, "data", "ecommerce_cleaned.csv"), index=False)

    insights = {
        "rows": int(len(df)), "columns": int(df.shape[1]),
        "purchase_rate": purchase_rate,
        "missing_by_column": {k: int(v) for k, v in missing.items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_features": numeric, "categorical_features": categorical,
        "metrics": metrics,
        "top_positive_drivers": coefs[coefs.coefficient > 0].head(8)[
            ["feature", "coefficient", "odds_ratio"]].to_dict("records"),
        "top_negative_drivers": coefs[coefs.coefficient < 0].head(8)[
            ["feature", "coefficient", "odds_ratio"]].to_dict("records"),
        "best_segments": segments.sort_values("purchase_rate", ascending=False)
            .head(8).to_dict("records"),
        "worst_segments": segments.sort_values("purchase_rate")
            .head(8).to_dict("records"),
    }
    with open(os.path.join(REP, "insights.json"), "w") as f:
        json.dump(insights, f, indent=2, default=str)
    print("\nSaved model, cleaned data, reports/insights.json")


if __name__ == "__main__":
    main()
