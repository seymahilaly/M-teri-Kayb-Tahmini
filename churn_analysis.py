"""Cell2Cell US telecom churn: reproducible baseline model comparison."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "Cell2Cell-train.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/dilayapici/Customer-Churn-Analysis/"
    "main/cell2celltrain.csv"
)
LEAKAGE_COLUMNS = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]


def load_data() -> pd.DataFrame:
    """Read Cell2Cell records or fetch the public mirror if absent."""
    if not DATA_PATH.exists():
        import urllib.request

        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Cell2Cell verisi indiriliyor...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def main() -> None:
    df = load_data()
    print(f"Ham veri: {df.shape[0]:,} müşteri × {df.shape[1]} sütun")
    print("Hedef dağılımı:")
    print(df["Churn"].value_counts().rename(index={"No": "Kaldı", "Yes": "Ayrıldı"}))

    # This is the standard Cell2Cell modelling subset: exclude rows without revenue.
    df = df.dropna(subset=["MonthlyRevenue", "Churn"]).copy()
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    # Customer ID is not a behavioral input. Retention contact fields can be
    # consequences of a churn-risk intervention and would leak the outcome.
    X = df.drop(columns=["CustomerID", "Churn", *LEAKAGE_COLUMNS], errors="ignore")
    y = df["Churn"]
    print(f"Model verisi: {len(df):,} müşteri; kayıp oranı: {y.mean():.1%}")
    print("Model girdisi: %d değişken; kimlik ve 3 elde-tutma alanı çıkarıldı." % X.shape[1])

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
        ]), categorical),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Lojistik Regresyon": LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
    }
    rows = []
    for name, estimator in models.items():
        model = Pipeline([("prep", prep), ("classifier", estimator)])
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, prediction),
            "Precision": precision_score(y_test, prediction, zero_division=0),
            "Recall": recall_score(y_test, prediction, zero_division=0),
            "F1": f1_score(y_test, prediction, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probability),
        })
        print(f"\n--- {name} ---")
        print("Karışıklık matrisi (gerçek satır, tahmin sütunu):")
        print(confusion_matrix(y_test, prediction))
        print(classification_report(
            y_test, prediction, target_names=["Kalmış", "Ayrılmış"], zero_division=0
        ))
    print("\nModel karşılaştırması:")
    print(pd.DataFrame(rows).set_index("Model").round(3).to_string())
    tenure_rates = (df.assign(TenureGroup=pd.cut(
        df["MonthsInService"], bins=[-1, 12, 24, 36, 100],
        labels=["0–12", "13–24", "25–36", "37+"],
    )).groupby("TenureGroup", observed=True)["Churn"].mean() * 100).round(1)
    print("\nHizmet süresine göre betimsel kayıp oranı (%):")
    print(tenure_rates.to_string())


if __name__ == "__main__":
    main()
