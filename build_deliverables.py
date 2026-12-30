"""Build the PDF report and Jupyter notebook for Project 4."""
import json
import os

import nbformat as nbf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "reports", "insights.json")) as f:
    ins = json.load(f)
m = ins["metrics"]


def pct(x):
    return f"{100 * x:.2f}%"


def build_pdf():
    path = os.path.join(BASE, "reports", "Ecommerce_Purchase_Prediction_Report.pdf")
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=20, leading=24,
                        textColor=colors.HexColor("#1b5e20"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#2e7d32"))
    body = styles["BodyText"]
    doc = SimpleDocTemplate(path, pagesize=A4, topMargin=16 * mm, bottomMargin=16 * mm,
                            leftMargin=16 * mm, rightMargin=16 * mm,
                            title="E-Commerce Customer Purchase Prediction - Kishore V R")
    story = [
        Paragraph("E-Commerce Customer Purchase Prediction<br/>Using Logistic Regression", h1),
        Spacer(1, 4 * mm),
        Paragraph("Sapphire IQ AI/ML Internship — Project 4<br/>Kishore V R | ShopSmart case study", body),
        Spacer(1, 6 * mm),
        Paragraph("Executive summary", h2),
        Paragraph(
            "ShopSmart records demographics, browsing activity, cart details and purchase "
            "history for every session but could not tell who will buy. Using 10,000 customer "
            "sessions (64.80% ending in a purchase), I cleaned the data, explored what separates "
            "buyers from browsers, and trained a Logistic Regression model that predicts purchase "
            f"probability for a new session. On a held-out test set of 2,000 sessions the model "
            f"reaches {pct(m['accuracy'])} accuracy, {pct(m['precision'])} precision, "
            f"{pct(m['recall'])} recall, an F1-score of {m['f1']:.3f} and ROC-AUC of "
            f"{m['roc_auc']:.3f} — it catches about 87 of every 100 actual buyers, which is what "
            "marketing needs to target offers before the customer leaves.", body),
        Spacer(1, 3 * mm),
        Paragraph("Dataset &amp; preprocessing", h2),
        Paragraph(
            "19 columns: Customer_ID, 12 numeric features (Age, Session_Duration_Min, Pages_Viewed, "
            "Products_Viewed, Cart_Items, Cart_Value_INR, Discount_Percent, Previous_Orders, "
            "Days_Since_Last_Visit, Email_Open_Rate, Customer_Rating, Returns_Last_Year), "
            "5 categorical features (Gender, Device_Type, Traffic_Source, Membership_Type, "
            "Payment_Method) and the binary target Purchase (1 = Purchase, 0 = No Purchase). "
            "No duplicate rows or Customer_IDs. Missing values affected 11 columns "
            "(145–325 cells each, e.g. Customer_Rating and Cart_Value_INR 325 each) and were "
            "imputed with the median (numeric) / mode (categorical). Extreme outliers were present "
            "(session duration up to 228 min, cart value up to Rs 88,343, days since last visit up "
            "to 672) and were clipped to IQR fences fitted on the training data only, so no test "
            "information leaks into preprocessing. Categoricals were one-hot encoded and numeric "
            "features standardised before Logistic Regression.", body),
        Spacer(1, 3 * mm),
        Image(os.path.join(BASE, "images", "target_balance.png"), width=150 * mm, height=60 * mm),
        Image(os.path.join(BASE, "images", "missing_values.png"), width=145 * mm, height=72 * mm),
        PageBreak(),
        Paragraph("Exploratory findings", h2),
        Paragraph(
            "Premium members convert best (72.1% purchase rate vs 66.1% Regular and 61.0% New). "
            "Email traffic converts at 70.1%, ahead of Paid Ads (65.1%), Organic and Social Media "
            "(63.5% each) and Referral (63.0%). Tablet (67.1%) and Desktop (66.7%) sessions convert "
            "slightly better than Mobile (63.6%), even though mobile is 61% of traffic. Gender and "
            "payment method barely differ. Buyers spend longer, view more pages/products, carry more "
            "cart items and higher cart value, and have more previous orders; a long gap since the "
            "last visit works against purchase.", body),
        Spacer(1, 3 * mm),
        Image(os.path.join(BASE, "images", "purchase_rate_by_segment.png"),
              width=160 * mm, height=107 * mm),
        Image(os.path.join(BASE, "images", "numeric_by_purchase.png"),
              width=165 * mm, height=94 * mm),
        PageBreak(),
        Image(os.path.join(BASE, "images", "correlation_heatmap.png"),
              width=155 * mm, height=127 * mm),
        Spacer(1, 3 * mm),
        Paragraph("Model", h2),
        Paragraph(
            "Stratified 80/20 train-test split (8,000 / 2,000). Plain Logistic Regression and a "
            "class-weighted (balanced) variant were compared with 5-fold cross-validation on the "
            "training set; the plain model won on F1 (CV F1 0.788 vs 0.711, CV ROC-AUC 0.727 for "
            "both) and was selected. The full preprocessing + model pipeline is saved as "
            "models/logistic_regression_pipeline.joblib and predict.py scores new customers "
            "(demo: high-intent customer 99.7% purchase probability, low-intent 2.9%).", body),
        Spacer(1, 3 * mm),
    ]
    rows = [["Metric", "Test-set value"],
            ["Accuracy", pct(m["accuracy"])],
            ["Precision", pct(m["precision"])],
            ["Recall", pct(m["recall"])],
            ["F1-score", f"{m['f1']:.4f}"],
            ["ROC-AUC", f"{m['roc_auc']:.4f}"],
            ["Confusion matrix [[TN, FP], [FN, TP]]", str(m["confusion_matrix"])],
            ["Youden-J threshold (secondary)", f"{m['youden_threshold']:.3f}"]]
    table = Table(rows, colWidths=[85 * mm, 60 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2e7d32")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#e8f5e9")]),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [table, Spacer(1, 4 * mm),
              Image(os.path.join(BASE, "images", "confusion_matrix.png"),
                    width=105 * mm, height=88 * mm),
              Image(os.path.join(BASE, "images", "roc_curve.png"),
                    width=115 * mm, height=99 * mm),
              PageBreak(),
              Paragraph("What drives purchase?", h2),
              Paragraph(
                  "Standardised coefficients (odds ratio per 1-SD increase): Cart_Items is the "
                  "strongest driver (+0.58, odds x1.78), followed by Cart_Value_INR (+0.41, x1.51), "
                  "Premium membership (+0.39, x1.48), Email traffic (+0.32, x1.38), session "
                  "duration (+0.27), pages viewed (+0.26), products viewed (+0.26) and previous "
                  "orders (+0.22). Days since last visit is the strongest negative driver "
                  "(-0.21, odds x0.81): customers who have been away longer are less likely to buy. "
                  "New membership also pulls probability down (-0.15).", body),
              Spacer(1, 3 * mm),
              Image(os.path.join(BASE, "images", "feature_coefficients.png"),
                    width=155 * mm, height=108 * mm),
              Image(os.path.join(BASE, "images", "probability_distribution.png"),
                    width=145 * mm, height=81 * mm),
              Spacer(1, 3 * mm),
              Paragraph("Business recommendations", h2),
              Paragraph(
                  "1) Score live sessions and trigger offers (discount, free shipping, chat help) "
                  "for the mid-probability band, where a nudge can flip the outcome; high-probability "
                  "customers need no discount. 2) Protect the cart: items in cart is the top signal, "
                  "so cart-abandonment emails/push within hours should recover the most revenue — "
                  "email already converts best. 3) Grow Premium membership and re-engage lapsed "
                  "visitors early, before days-since-visit drags probability down. 4) Improve the "
                  "mobile checkout experience: mobile is most of the traffic but converts worst. "
                  "5) Use the 0.63 Youden threshold when precision matters more (e.g. costly offers): "
                  "precision rises to 79.2% at 69.3% recall.", body),
              Spacer(1, 3 * mm),
              Paragraph("Limitations &amp; next steps", h2),
              Paragraph(
                  "Logistic Regression assumes a linear log-odds relationship; tree models "
                  "(Random Forest / XGBoost) and interaction features may lift AUC further. "
                  "The dataset is a single snapshot without timestamps, so time-based validation "
                  "was not possible. Next steps: probability calibration, SHAP explanations for "
                  "the marketing team, and A/B testing offers on the mid-probability segment.", body),
              Spacer(1, 3 * mm),
              Paragraph("Reproduce: pip install -r requirements.txt &amp;&amp; python analysis.py "
                        "&amp;&amp; python predict.py", body)]
    doc.build(story)
    print("PDF:", path)


def build_notebook():
    nb = nbf.v4.new_notebook()
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    nb.cells = [
        md("# E-Commerce Customer Purchase Prediction Using Logistic Regression\n"
           "**Sapphire IQ AI/ML Internship — Project 4 | Kishore V R**\n\n"
           "Predict whether a ShopSmart customer purchases during a session "
           "(1 = Purchase, 0 = No Purchase) from demographics, browsing activity, "
           "cart details and purchase history (10,000 records)."),
        md("## 1. Load & inspect the data"),
        code("import pandas as pd, numpy as np\n"
             "df = pd.read_csv('data/Ecommerce_Purchase_Prediction_DataSet.csv')\n"
             "print(df.shape)\ndf.head()"),
        code("df.info()\nprint('Missing values:')\nprint(df.isna().sum()[df.isna().sum() > 0])\n"
             "print('Duplicates:', df.duplicated().sum())\n"
             "print(df['Purchase'].value_counts(normalize=True))  # 64.8% purchase"),
        md("## 2. EDA — what separates buyers from browsers?\n"
           "Premium members convert at 72.1% (vs 61.0% New), email traffic at 70.1%, "
           "and mobile converts worst (63.6%) despite being most of the traffic. "
           "Charts are generated by `analysis.py` into `images/`."),
        code("for c in ['Membership_Type', 'Traffic_Source', 'Device_Type', 'Gender']:\n"
             "    print(c)\n    print(df.groupby(c)['Purchase'].agg(['count', 'mean']).round(3))\n"),
        code("numeric = df.select_dtypes(include=[np.number]).columns.drop('Purchase')\n"
             "df.groupby('Purchase')[numeric].mean().T.round(2)"),
        md("## 3. Preprocessing\n"
           "- Missing: median (numeric) / mode (categorical) imputation\n"
           "- Outliers: clipped to IQR fences fitted on the **training set only** "
           "(`preprocessing.OutlierClipper`) — extremes like 228-min sessions and "
           "Rs 88,343 carts are pulled back without leaking test data\n"
           "- Categoricals: one-hot encoding; numeric: standard scaling"),
        md("## 4. Train Logistic Regression (stratified 80/20, 5-fold CV model selection)"),
        code("from sklearn.compose import ColumnTransformer\n"
             "from sklearn.impute import SimpleImputer\n"
             "from sklearn.linear_model import LogisticRegression\n"
             "from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate\n"
             "from sklearn.pipeline import Pipeline\n"
             "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
             "from preprocessing import OutlierClipper\n\n"
             "categorical = ['Gender', 'Device_Type', 'Traffic_Source', 'Membership_Type', 'Payment_Method']\n"
             "X = df.drop(columns=['Purchase', 'Customer_ID']); y = df['Purchase']\n"
             "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n\n"
             "prep = ColumnTransformer([\n"
             "    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),\n"
             "                      ('clipper', OutlierClipper()),\n"
             "                      ('scaler', StandardScaler())]), list(numeric)),\n"
             "    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),\n"
             "                      ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical)])\n"
             "model = Pipeline([('prep', prep), ('clf', LogisticRegression(max_iter=1000, random_state=42))])\n"
             "model.fit(X_train, y_train)"),
        md("## 5. Evaluate — Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix"),
        code("from sklearn.metrics import (accuracy_score, precision_score, recall_score,\n"
             "                             f1_score, roc_auc_score, confusion_matrix, classification_report)\n"
             "pred = model.predict(X_test); prob = model.predict_proba(X_test)[:, 1]\n"
             "print('Accuracy ', round(accuracy_score(y_test, pred), 4))\n"
             "print('Precision', round(precision_score(y_test, pred), 4))\n"
             "print('Recall   ', round(recall_score(y_test, pred), 4))\n"
             "print('F1       ', round(f1_score(y_test, pred), 4))\n"
             "print('ROC-AUC  ', round(roc_auc_score(y_test, prob), 4))\n"
             "print('Confusion matrix:\\n', confusion_matrix(y_test, pred))\n"
             "print(classification_report(y_test, pred, target_names=['No Purchase', 'Purchase']))"),
        md(f"**Test results (2,000 sessions):** Accuracy {pct(m['accuracy'])}, "
           f"Precision {pct(m['precision'])}, Recall {pct(m['recall'])}, "
           f"F1 {m['f1']:.3f}, ROC-AUC {m['roc_auc']:.3f}, "
           f"confusion matrix {m['confusion_matrix']}. "
           "The model catches ~87% of actual buyers — the right trade-off for targeting offers."),
        md("## 6. Predict new customers\n"
           "`predict.py` loads the saved pipeline and scores new sessions with a "
           "probability + intent segment (Low intent / Browsing / Likely buyer / High intent)."),
        code("from predict import predict_customers, DEMO\npredict_customers(DEMO)"),
        md("## Key drivers & recommendations\n"
           "Cart_Items (+0.58), Cart_Value_INR (+0.41), Premium membership (+0.39) and "
           "Email traffic (+0.32) push purchase probability up; Days_Since_Last_Visit "
           "(-0.21) pulls it down. Target mid-probability sessions with offers, run "
           "cart-abandonment recovery fast, grow Premium, re-engage lapsed visitors "
           "early, and fix mobile checkout. Full details: "
           "`reports/Ecommerce_Purchase_Prediction_Report.pdf`."),
    ]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}}
    path = os.path.join(BASE, "Ecommerce_Purchase_Prediction.ipynb")
    with open(path, "w") as f:
        nbf.write(nb, f)
    print("Notebook:", path)


if __name__ == "__main__":
    build_pdf()
    build_notebook()
