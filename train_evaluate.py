import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.preprocessing import load_churn_data, build_preprocessing_pipeline


def run_evaluation():
    df = load_churn_data()
    X = df.drop(columns=["CustomerID", "Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression (SelectKBest=12)": build_preprocessing_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            k_features=12,
        ),
        "Random Forest (SelectKBest=12)": build_preprocessing_pipeline(
            RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
            k_features=12,
        ),
        "Gradient Boosting (Full Pipeline)": build_preprocessing_pipeline(
            GradientBoostingClassifier(random_state=42),
            k_features=None,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        cv_auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()
        rows.append({
            "Pipeline": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds), 4),
            "F1_Score": round(f1_score(y_test, preds), 4),
            "Test_ROC_AUC": round(roc_auc_score(y_test, probs), 4),
            "CV_5Fold_ROC_AUC": round(cv_auc, 4),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    results_df = run_evaluation()
    print(results_df.to_string(index=False))
