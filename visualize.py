import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.feature_engineering import ChurnFeatureEngineer
from src.preprocessing import load_churn_data, build_column_transformer

sns.set_theme(style="whitegrid")


def plot_importance_and_correlation():
    df = load_churn_data()
    X = df.drop(columns=["CustomerID", "Churn"])
    y = df["Churn"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    fe = ChurnFeatureEngineer()
    X_train_fe = fe.fit_transform(X_train)
    prep = build_column_transformer()
    X_train_prep = prep.fit_transform(X_train_fe)

    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    rf.fit(X_train_prep, y_train)

    feat_names = prep.get_feature_names_out()
    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "Importance": rf.feature_importances_,
    }).sort_values(by="Importance", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(data=imp_df.head(10), x="Importance", y="Feature", ax=axes[0], palette="viridis")
    axes[0].set_title("Top 10 Features by Random Forest Importance")

    corr_cols = [
        "Tenure", "MonthlyCharges", "TotalCharges", "CLV",
        "Payment_Efficiency", "Avg_Monthly_Spend", "Charge_Momentum",
        "Is_Early_Tenure", "Churn",
    ]
    fe_all = ChurnFeatureEngineer().fit_transform(X)
    fe_all["Churn"] = y
    sns.heatmap(fe_all[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
    axes[1].set_title("Engineered Feature Correlation Matrix")

    plt.tight_layout()
    plt.show()
    return imp_df


if __name__ == "__main__":
    df_imp = plot_importance_and_correlation()
    print(df_imp.to_string(index=False))
