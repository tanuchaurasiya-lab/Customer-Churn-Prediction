import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-specific customer churn features inside a scikit-learn Pipeline."""

    def __init__(self):
        self.median_monthly_charge_ = None

    def fit(self, X, y=None):
        self.median_monthly_charge_ = float(X["MonthlyCharges"].median())
        return self

    def transform(self, X):
        d = X.copy()
        d["CLV"] = d["Tenure"] * d["MonthlyCharges"]
        d["Payment_Efficiency"] = d["TotalCharges"] / (d["Tenure"] * d["MonthlyCharges"] + 1e-5)
        d["Avg_Monthly_Spend"] = d["TotalCharges"] / np.maximum(d["Tenure"], 1)
        d["Charge_Momentum"] = d["MonthlyCharges"] / (d["Avg_Monthly_Spend"] + 1e-5)
        d["Is_Early_Tenure"] = (d["Tenure"] <= 12).astype(int)
        d["Is_ElectronicCheck"] = (d["PaymentMethod"] == "Electronic Check").astype(int)
        d["HighCharge_M2M"] = (
            (d["Contract"] == "Month-to-month") & (d["MonthlyCharges"] > self.median_monthly_charge_)
        ).astype(int)
        return d
