import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline

from src.feature_engineering import ChurnFeatureEngineer


def find_csv(filename):
    candidates = [
        filename,
        os.path.join("data", filename),
        os.path.join("..", filename),
        os.path.join("..", "data", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not locate '{filename}' from '{os.getcwd()}'.")


def load_churn_data(filename="churn_data.csv"):
    for name in [filename, "customer_churn.csv"]:
        try:
            return pd.read_csv(find_csv(name))
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"Could not locate '{filename}' or 'customer_churn.csv' in '{os.getcwd()}'.")


def audit_outliers(df, cols=("Tenure", "MonthlyCharges", "TotalCharges")):
    rows = []
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        z_outliers = int((np.abs(stats.zscore(df[col])) > 3).sum())
        rows.append({
            "Feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Lower_Fence": round(lower, 2),
            "Upper_Fence": round(upper, 2),
            "IQR_Outliers": iqr_outliers,
            "ZScore_Outliers_gt3": z_outliers,
        })
    return pd.DataFrame(rows)


def demonstrate_encodings(df):
    le = LabelEncoder()
    paperless_enc = le.fit_transform(df["PaperlessBilling"])

    oe = OrdinalEncoder(categories=[["Month-to-month", "One year", "Two year"]])
    contract_enc = oe.fit_transform(df[["Contract"]])

    ohe = OneHotEncoder(drop="first", sparse_output=False)
    payment_enc = ohe.fit_transform(df[["PaymentMethod"]])

    return {
        "label_paperless": (list(le.classes_), paperless_enc.shape),
        "ordinal_contract": (oe.categories_[0].tolist(), contract_enc.shape),
        "onehot_payment": (ohe.get_feature_names_out().tolist(), payment_enc.shape),
    }


def build_column_transformer():
    return ColumnTransformer(
        transformers=[
            ("ord_contract", OrdinalEncoder(categories=[["Month-to-month", "One year", "Two year"]]), ["Contract"]),
            ("ord_paperless", OrdinalEncoder(categories=[["No", "Yes"]]), ["PaperlessBilling"]),
            ("ohe_payment", OneHotEncoder(drop="first", sparse_output=False), ["PaymentMethod"]),
            ("std_scaler", StandardScaler(), ["Tenure", "MonthlyCharges", "TotalCharges", "CLV", "Avg_Monthly_Spend"]),
            ("mm_scaler", MinMaxScaler(), ["Payment_Efficiency", "Charge_Momentum"]),
            ("passthrough", "passthrough", ["SeniorCitizen", "Is_Early_Tenure", "Is_ElectronicCheck", "HighCharge_M2M"]),
        ]
    )


def build_preprocessing_pipeline(classifier, k_features=12):
    steps = [
        ("fe", ChurnFeatureEngineer()),
        ("prep", build_column_transformer()),
    ]
    if k_features is not None:
        steps.append(("select", SelectKBest(score_func=mutual_info_classif, k=k_features)))
    steps.append(("clf", classifier))
    return Pipeline(steps)
