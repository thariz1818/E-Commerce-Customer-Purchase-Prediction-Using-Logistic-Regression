# E-Commerce Customer Purchase Prediction Using Logistic Regression

Sapphire IQ AI/ML Internship — **Project 4** | Thariz Hamza

Predicts whether a ShopSmart customer will purchase during a website session
(**1 = Purchase, 0 = No Purchase**) from demographics, browsing activity, cart
details and purchase history — so marketing can target likely buyers before
they leave.

**Report:** `reports/Ecommerce_Purchase_Prediction_Report.pdf` ·
**Notebook:** `Ecommerce_Purchase_Prediction.ipynb` ·
**Model:** `models/logistic_regression_pipeline.joblib` (score new customers with `predict.py`)

## Results (held-out test set, 2,000 sessions)

| Metric | Value |
|---|---|
| Accuracy | **70.35%** |
| Precision | **72.60%** |
| Recall | **87.11%** |
| F1-score | **0.792** |
| ROC-AUC | **0.740** |
| Confusion matrix [[TN, FP], [FN, TP]] | [[278, 426], [167, 1129]] |

The model catches ~87 of every 100 actual buyers — the right trade-off for
targeting offers. A secondary Youden-J threshold of 0.63 trades recall for
79.2% precision when offers are costly.

## Dataset

10,000 customer sessions × 19 columns: 12 numeric features (Age,
Session_Duration_Min, Pages_Viewed, Products_Viewed, Cart_Items,
Cart_Value_INR, Discount_Percent, Previous_Orders, Days_Since_Last_Visit,
Email_Open_Rate, Customer_Rating, Returns_Last_Year), 5 categorical features
(Gender, Device_Type, Traffic_Source, Membership_Type, Payment_Method) and the
binary target `Purchase` (64.80% purchase rate). No duplicates; missing values
in 11 columns (145–325 cells each).

## Method

1. **EDA** — target balance, purchase rate by segment, numeric distributions by
   outcome, correlation heatmap, missing-value and outlier scans
   (`reports/*.csv`, `images/*.png`).
2. **Preprocessing** — median/mode imputation; outliers clipped to IQR fences
   fitted on the training data only (`preprocessing.OutlierClipper`, extremes
   like 228-min sessions / ₹88,343 carts); one-hot encoding; standard scaling.
3. **Model** — Logistic Regression, stratified 80/20 split. Plain vs
   class-weighted variants compared with 5-fold CV (plain won: CV F1 0.788 vs
   0.711, CV ROC-AUC 0.727 both).
4. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix,
   ROC curve, coefficient/odds-ratio analysis.
5. **Prediction** — saved pipeline + `predict.py` returns purchase probability
   and intent segment (Low intent / Browsing / Likely buyer / High intent) for
   new customers. Demo: high-intent 99.7%, low-intent 2.9%.

## Key insights

- **Top drivers:** Cart_Items (+0.58, odds ×1.78 per SD), Cart_Value_INR (+0.41,
  ×1.51), Premium membership (+0.39, ×1.48), Email traffic (+0.32, ×1.38),
  session duration, pages/products viewed, previous orders.
- **Strongest negative:** Days_Since_Last_Visit (−0.21, ×0.81) — lapsed
  visitors buy less; New membership also pulls probability down.
- Premium members convert at **72.1%** vs Regular 66.1% / New 61.0%. Email
  traffic converts best (**70.1%**); mobile is 61% of traffic but converts
  worst (63.6% vs Tablet 67.1%, Desktop 66.7%). Gender/payment barely matter.

## Recommendations

Score live sessions and nudge the mid-probability band with offers (don't
discount sure buyers); run fast cart-abandonment recovery (cart is the top
signal, email converts best); grow Premium membership; re-engage lapsed
visitors early; improve mobile checkout.

## Run

```bash
pip install -r requirements.txt
python analysis.py            # EDA + training + evaluation + charts + saved model
python build_deliverables.py  # PDF report + notebook
python predict.py             # demo predictions for 3 sample customers
python predict.py --csv new_customers.csv --out predictions.csv
```

## Structure

```
analysis.py            EDA, preprocessing, training, evaluation
preprocessing.py       OutlierClipper (IQR fences, train-fitted)
predict.py             score new customers with the saved pipeline
build_deliverables.py  PDF report + notebook builder
data/                  raw dataset + cleaned copy
images/                9 charts (EDA + evaluation)
reports/               PDF report, insights.json, summary CSVs
models/                saved Logistic Regression pipeline
```

![Target balance](images/target_balance.png)
![Purchase rate by segment](images/purchase_rate_by_segment.png)
![Confusion matrix](images/confusion_matrix.png)
![ROC curve](images/roc_curve.png)
![Feature coefficients](images/feature_coefficients.png)
