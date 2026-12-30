"""
Predict purchase probability for new ShopSmart customers.

Usage:
    python predict.py            # runs the built-in demo customers
    python predict.py --csv new_customers.csv --out predictions.csv

The CSV must contain the same feature columns as the training data
(Customer_ID optional, Purchase not needed).
"""
import argparse
import os

import joblib
import pandas as pd

import preprocessing  # noqa: F401  (needed to unpickle OutlierClipper)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(BASE, "models", "logistic_regression_pipeline.joblib")


def load_model():
    return joblib.load(MODEL)


def predict_customers(df, model=None):
    model = model or load_model()
    X = df.drop(columns=[c for c in ["Purchase"] if c in df.columns])
    prob = model.predict_proba(X)[:, 1]
    out = pd.DataFrame({
        "Customer_ID": df["Customer_ID"] if "Customer_ID" in df else range(1, len(df) + 1),
        "purchase_probability": prob.round(4),
        "prediction": ["Purchase" if p >= 0.5 else "No Purchase" for p in prob],
        "segment": pd.cut(prob, [0, 0.3, 0.5, 0.7, 1.01],
                          labels=["Low intent", "Browsing", "Likely buyer", "High intent"]),
    })
    return out


DEMO = pd.DataFrame([
    # High-intent: premium member, long session, items in cart, repeat buyer
    dict(Customer_ID="DEMO-HIGH", Age=32, Gender="Female", Device_Type="Mobile",
         Traffic_Source="Organic", Membership_Type="Premium", Payment_Method="UPI",
         Session_Duration_Min=18.5, Pages_Viewed=22, Products_Viewed=15, Cart_Items=4,
         Cart_Value_INR=7499, Discount_Percent=20, Previous_Orders=12,
         Days_Since_Last_Visit=3, Email_Open_Rate=0.72, Customer_Rating=4.6,
         Returns_Last_Year=0),
    # Low-intent: new visitor, short session, empty cart
    dict(Customer_ID="DEMO-LOW", Age=21, Gender="Male", Device_Type="Desktop",
         Traffic_Source="Social Media", Membership_Type="Regular",
         Payment_Method="Cash on Delivery", Session_Duration_Min=1.2, Pages_Viewed=2,
         Products_Viewed=1, Cart_Items=0, Cart_Value_INR=0, Discount_Percent=0,
         Previous_Orders=0, Days_Since_Last_Visit=90, Email_Open_Rate=0.02,
         Customer_Rating=3.1, Returns_Last_Year=2),
    # Mid-intent: regular member, moderate browsing, one item in cart
    dict(Customer_ID="DEMO-MID", Age=27, Gender="Female", Device_Type="Tablet",
         Traffic_Source="Paid Ads", Membership_Type="Regular", Payment_Method="Debit Card",
         Session_Duration_Min=7.4, Pages_Viewed=9, Products_Viewed=6, Cart_Items=1,
         Cart_Value_INR=1899, Discount_Percent=10, Previous_Orders=3,
         Days_Since_Last_Visit=14, Email_Open_Rate=0.35, Customer_Rating=4.0,
         Returns_Last_Year=1),
])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="CSV of new customers to score")
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()
    if args.csv:
        result = predict_customers(pd.read_csv(args.csv))
        result.to_csv(args.out, index=False)
        print(result.to_string(index=False))
        print(f"\nSaved to {args.out}")
    else:
        print(predict_customers(DEMO).to_string(index=False))
