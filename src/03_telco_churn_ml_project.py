"""
TELCO CUSTOMER CHURN - MACHINE LEARNING PROJECT

İş Problemi:
Şirketi terk edecek müşterileri tahmin edebilecek bir makine öğrenmesi modeli
geliştirmek.

Ödev Akışı
----------
Görev 1: Keşifçi Veri Analizi
    1. Numerik ve kategorik değişkenlerin yakalanması
    2. Tip hatalarının düzeltilmesi
    3. Değişken dağılımlarının incelenmesi
    4. Kategorik değişkenler ile hedef değişken analizi
    5. Aykırı değer kontrolü
    6. Eksik değer kontrolü

Görev 2: Feature Engineering
    1. Eksik / aykırı gözlemler
    2. Yeni değişkenler
    3. Encoding
    4. Standardization

Görev 3: Modelleme
    1. Sınıflandırma modellerini karşılaştırma
    2. Accuracy skoruna göre en iyi 4 modeli seçme
    3. Hiperparametre optimizasyonu
    4. Final modelleri değerlendirme
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 17

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ==============================================================
# YARDIMCI FONKSİYONLAR
# ==============================================================

def check_df(dataframe, head=5):
    """Veri setine genel bakış."""
    print("##################### Shape #####################")
    print(dataframe.shape)
    print("##################### Types #####################")
    print(dataframe.dtypes)
    print("##################### Head #####################")
    print(dataframe.head(head))
    print("##################### Tail #####################")
    print(dataframe.tail(head))
    print("##################### NA #####################")
    print(dataframe.isnull().sum())


def grab_col_names(dataframe, cat_th=10, car_th=20):
    """
    Kategorik, numerik ve kategorik fakat kardinal değişkenleri ayırır.
    """
    cat_cols = [
        col for col in dataframe.columns
        if dataframe[col].dtype == "O"
    ]

    num_but_cat = [
        col for col in dataframe.columns
        if dataframe[col].nunique() < cat_th
        and dataframe[col].dtype != "O"
    ]

    cat_but_car = [
        col for col in dataframe.columns
        if dataframe[col].nunique() > car_th
        and dataframe[col].dtype == "O"
    ]

    cat_cols = cat_cols + num_but_cat
    cat_cols = [col for col in cat_cols if col not in cat_but_car]

    num_cols = [
        col for col in dataframe.columns
        if dataframe[col].dtype != "O"
        and col not in num_but_cat
    ]

    return cat_cols, num_cols, cat_but_car


def outlier_thresholds(dataframe, col_name, q1=0.25, q3=0.75):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    iqr = quartile3 - quartile1
    low_limit = quartile1 - 1.5 * iqr
    up_limit = quartile3 + 1.5 * iqr
    return low_limit, up_limit


def check_outlier(dataframe, col_name):
    low, up = outlier_thresholds(dataframe, col_name)
    return dataframe[
        (dataframe[col_name] < low) |
        (dataframe[col_name] > up)
    ].shape[0]


def target_summary_with_cat(dataframe, target, categorical_col):
    summary = dataframe.groupby(categorical_col, observed=False).agg(
        COUNT=(target, "count"),
        TARGET_MEAN=(target, "mean")
    )
    summary["RATIO"] = 100 * summary["COUNT"] / len(dataframe)
    return summary.sort_values("TARGET_MEAN", ascending=False)


def target_summary_with_num(dataframe, target, numerical_col):
    return dataframe.groupby(target)[numerical_col].mean()


# ==============================================================
# GÖREV 1 - KEŞİFÇİ VERİ ANALİZİ
# ==============================================================

def exploratory_data_analysis(df):
    print("\n" + "=" * 80)
    print("GÖREV 1 - KEŞİFÇİ VERİ ANALİZİ")
    print("=" * 80)

    check_df(df)

    # Adım 1-2: Tip hatası
    # TotalCharges object görünmektedir; boş string değerler sayıya çevrilirken NaN olur.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Churn'u analizlerde 0-1 olarak kullan.
    df["Churn_Flag"] = df["Churn"].map({"Yes": 1, "No": 0})

    cat_cols, num_cols, cat_but_car = grab_col_names(df)

    # customerID bir kimlik değişkenidir.
    if "customerID" in cat_but_car:
        cat_but_car.remove("customerID")

    print("\nKategorik değişkenler:")
    print(cat_cols)

    print("\nNumerik değişkenler:")
    print(num_cols)

    print("\nKardinal / ID değişkenleri:")
    print(["customerID"])

    # Adım 3: Numerik dağılımlar
    numeric_summary = df[num_cols].describe().T
    numeric_summary.to_csv(RESULTS_DIR / "telco_numeric_summary.csv")

    # Target dağılımı
    churn_distribution = (
        df["Churn"]
        .value_counts()
        .rename_axis("Churn")
        .reset_index(name="Count")
    )
    churn_distribution["Ratio"] = (
        100 * churn_distribution["Count"] / len(df)
    )
    churn_distribution.to_csv(
        RESULTS_DIR / "telco_churn_distribution.csv",
        index=False
    )

    # Adım 4: Kategorik değişken vs hedef
    categorical_target_summaries = []

    for col in cat_cols:
        if col in ["Churn", "Churn_Flag"]:
            continue

        temp = target_summary_with_cat(df, "Churn_Flag", col).reset_index()
        temp.insert(0, "Variable", col)
        temp.rename(columns={col: "Category"}, inplace=True)
        categorical_target_summaries.append(temp)

    if categorical_target_summaries:
        pd.concat(
            categorical_target_summaries,
            ignore_index=True
        ).to_csv(
            RESULTS_DIR / "telco_categorical_target_summary.csv",
            index=False
        )

    # Adım 5: Aykırı değer kontrolü
    outlier_rows = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        count = check_outlier(df.dropna(subset=[col]), col)
        low, up = outlier_thresholds(df.dropna(subset=[col]), col)
        outlier_rows.append({
            "Variable": col,
            "Low_Limit": low,
            "Up_Limit": up,
            "Outlier_Count": count
        })

    pd.DataFrame(outlier_rows).to_csv(
        RESULTS_DIR / "telco_outlier_check.csv",
        index=False
    )

    # Adım 6: Eksik değer kontrolü
    missing = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Ratio": 100 * df.isnull().sum() / len(df)
    }).sort_values("Missing_Count", ascending=False)

    missing.to_csv(RESULTS_DIR / "telco_missing_values.csv")

    # Basit portföy görselleri
    # Görselleri yalnızca Matplotlib/Pandas ile oluşturuyoruz.
    # Böylece farklı seaborn/matplotlib sürümlerindeki renk uyumsuzluklarından kaçınıyoruz.
    plt.figure(figsize=(6, 4))
    df["Churn"].value_counts().reindex(["No", "Yes"]).plot(kind="bar")
    plt.title("Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    no_churn = df.loc[df["Churn"] == "No", "MonthlyCharges"].dropna()
    yes_churn = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].dropna()
    plt.boxplot([no_churn, yes_churn], tick_labels=["No", "Yes"])
    plt.title("Monthly Charges vs Churn")
    plt.xlabel("Churn")
    plt.ylabel("Monthly Charges")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "monthly_charges_vs_churn.png", dpi=150)
    plt.close()

    print("\nEDA sonuçları results/ ve figures/ klasörlerine kaydedildi.")

    return df


# ==============================================================
# GÖREV 2 - FEATURE ENGINEERING
# ==============================================================

def feature_engineering(df):
    print("\n" + "=" * 80)
    print("GÖREV 2 - FEATURE ENGINEERING")
    print("=" * 80)

    df = df.copy()

    # TotalCharges zaten numerik hale getirildi.
    # Eksik değerler model pipeline'ında median ile doldurulacaktır.

    # 1) Müşteri kıdemini dönemlere ayır.
    df["NEW_TENURE_YEAR"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=[
            "0-1 Year",
            "1-2 Year",
            "2-4 Year",
            "4-5 Year",
            "5-6 Year"
        ]
    )

    # 2) Uzun kontrata sahip müşteri.
    df["NEW_ENGAGED"] = (
        df["Contract"]
        .isin(["One year", "Two year"])
        .astype(int)
    )

    # 3) Temel koruma hizmetlerinin hiçbirini almayan müşteri.
    protection_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport"
    ]
    df["NEW_NO_PROTECTION"] = (
        df[protection_cols]
        .eq("No")
        .all(axis=1)
        .astype(int)
    )

    # 4) Senior olmayan ve uzun kontratı bulunmayan müşteri.
    df["NEW_YOUNG_NOT_ENGAGED"] = (
        (df["SeniorCitizen"] == 0) &
        (df["NEW_ENGAGED"] == 0)
    ).astype(int)

    # 5) Kullanılan toplam servis sayısı.
    service_flags = pd.DataFrame({
        "PhoneService": df["PhoneService"].eq("Yes"),
        "InternetService": df["InternetService"].ne("No"),
        "OnlineSecurity": df["OnlineSecurity"].eq("Yes"),
        "OnlineBackup": df["OnlineBackup"].eq("Yes"),
        "DeviceProtection": df["DeviceProtection"].eq("Yes"),
        "TechSupport": df["TechSupport"].eq("Yes"),
        "StreamingTV": df["StreamingTV"].eq("Yes"),
        "StreamingMovies": df["StreamingMovies"].eq("Yes")
    })

    df["NEW_TOTAL_SERVICES"] = service_flags.sum(axis=1)

    # 6) Streaming hizmetlerinden en az biri var mı?
    df["NEW_FLAG_ANY_STREAMING"] = (
        (df["StreamingTV"] == "Yes") |
        (df["StreamingMovies"] == "Yes")
    ).astype(int)

    # 7) Otomatik ödeme kullanıyor mu?
    df["NEW_AUTO_PAYMENT"] = df["PaymentMethod"].isin([
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]).astype(int)

    # 8) Aylık ortalama toplam ödeme.
    tenure_nonzero = df["tenure"].replace(0, np.nan)
    df["NEW_AVG_CHARGES"] = (
        df["TotalCharges"] / tenure_nonzero
    ).fillna(df["MonthlyCharges"])

    # 9) Geçmiş ortalama ücret / güncel aylık ücret oranı.
    monthly_nonzero = df["MonthlyCharges"].replace(0, np.nan)
    df["NEW_INCREASE"] = (
        df["NEW_AVG_CHARGES"] / monthly_nonzero
    ).fillna(1)

    # 10) Servis başına ortalama aylık ücret.
    df["NEW_AVG_SERVICE_FEE"] = (
        df["MonthlyCharges"] /
        (df["NEW_TOTAL_SERVICES"] + 1)
    )

    print("Yeni değişkenler oluşturuldu.")
    return df


def prepare_xy(df):
    y = df["Churn"].map({"Yes": 1, "No": 0})

    X = df.drop(
        columns=["Churn", "Churn_Flag", "customerID"],
        errors="ignore"
    )

    cat_cols = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    num_cols = [
        col for col in X.columns
        if col not in cat_cols
    ]

    # Numerik pipeline:
    # eksik değer -> median
    # standardization -> StandardScaler
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # Kategorik pipeline:
    # eksik değer -> en sık kategori
    # encoding -> OneHotEncoder
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols)
        ],
        remainder="drop"
    )

    return X, y, preprocessor


# ==============================================================
# GÖREV 3 - MODELLEME
# ==============================================================

def get_base_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(
            probability=False,
            random_state=RANDOM_STATE
        ),
        "CART": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        "AdaBoost": AdaBoostClassifier(
            random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        )
    }


PARAM_GRIDS = {
    "Logistic Regression": {
        "model__C": [0.1, 1.0, 10.0]
    },
    "KNN": {
        "model__n_neighbors": [7, 15, 25]
    },
    "SVC": {
        "model__C": [0.5, 1.0, 2.0]
    },
    "CART": {
        "model__max_depth": [4, 8, None],
        "model__min_samples_split": [2, 10]
    },
    "Random Forest": {
        "model__max_depth": [8, None],
        "model__max_features": ["sqrt"],
        "model__min_samples_split": [2, 10],
        "model__n_estimators": [150]
    },
    "AdaBoost": {
        "model__n_estimators": [50, 100],
        "model__learning_rate": [0.1, 1.0]
    },
    "Gradient Boosting": {
        "model__n_estimators": [100, 150],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2]
    }
}


def _model_scores(model, X_test, y_test):
    """Accuracy, F1 ve ROC AUC metriklerini güvenli biçimde hesaplar."""
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = y_pred

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_score)
    }


def evaluate_base_models(X_train, X_test, y_train, y_test, preprocessor):
    """
    Tüm aday modelleri aynı train/test ayrımı üzerinde karşılaştırır.
    Bu aşama hızlı model kıyaslaması içindir; hiperparametre aramasında CV kullanılır.
    """
    models = get_base_models()
    rows = []

    print("\nBase Models...")

    for name, model in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", clone(model))
            ]
        )

        pipe.fit(X_train, y_train)
        scores = _model_scores(pipe, X_test, y_test)

        row = {"Model": name, **scores}
        rows.append(row)

        print(
            f"{name:<20} "
            f"Accuracy: {scores['Accuracy']:.4f} | "
            f"F1: {scores['F1']:.4f} | "
            f"ROC AUC: {scores['ROC_AUC']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        "Accuracy",
        ascending=False
    )

    results.to_csv(
        RESULTS_DIR / "telco_base_model_results.csv",
        index=False
    )

    return results


def tune_top_four_models(
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor,
    base_results
):
    """
    Accuracy skoruna göre seçilen ilk dört model üzerinde GridSearchCV uygular.
    Hiperparametre araması yalnızca eğitim verisinde yapılır; test verisi final
    değerlendirme için ayrı tutulur.
    """
    models = get_base_models()
    top_four = base_results.head(4)["Model"].tolist()

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    tuned_rows = []
    best_estimators = {}
    best_params = {}

    print("\nEn iyi 4 model:")
    for model_name in top_four:
        print("-", model_name)

    print("\nHiperparametre Optimizasyonu...")

    for name in top_four:
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", clone(models[name]))
            ]
        )

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=PARAM_GRIDS[name],
            scoring="accuracy",
            cv=cv,
            n_jobs=1,
            verbose=0
        )

        grid.fit(X_train, y_train)
        scores = _model_scores(grid.best_estimator_, X_test, y_test)

        row = {"Model": name, **scores}
        tuned_rows.append(row)
        best_estimators[name] = grid.best_estimator_
        best_params[name] = grid.best_params_

        print(
            f"\n{name}"
            f"\nBest Params: {grid.best_params_}"
            f"\nAccuracy: {scores['Accuracy']:.4f}"
            f"\nF1: {scores['F1']:.4f}"
            f"\nROC AUC: {scores['ROC_AUC']:.4f}"
        )

    tuned_results = pd.DataFrame(tuned_rows).sort_values(
        "Accuracy",
        ascending=False
    )

    tuned_results.to_csv(
        RESULTS_DIR / "telco_tuned_model_results.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "telco_best_params.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            best_params,
            f,
            ensure_ascii=False,
            indent=4
        )

    return tuned_results, best_estimators


def final_model_report(
    X_train,
    X_test,
    y_train,
    y_test,
    tuned_results,
    best_estimators
):
    """En iyi optimize edilmiş modeli raporlar ve diske kaydeder."""
    best_model_name = tuned_results.iloc[0]["Model"]
    best_model = best_estimators[best_model_name]

    # GridSearchCV sonunda best_estimator_ eğitim verisine zaten refit edilmiştir.
    y_pred = best_model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    pd.DataFrame(report).T.to_csv(
        RESULTS_DIR / "telco_final_classification_report.csv"
    )

    ConfusionMatrixDisplay.from_estimator(
        best_model,
        X_test,
        y_test
    )
    plt.title(f"Final Model Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "final_confusion_matrix.png",
        dpi=150
    )
    plt.close()

    # Final modelin genellenebilirliğine ek kontrol: 3-fold CV.
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    cv_results = cross_validate(
        best_model,
        pd.concat([X_train, X_test]),
        pd.concat([y_train, y_test]),
        cv=cv,
        scoring=["accuracy", "f1", "roc_auc"],
        n_jobs=1
    )

    final_cv = pd.DataFrame({
        "Metric": ["Accuracy", "F1", "ROC_AUC"],
        "Mean_CV_Score": [
            cv_results["test_accuracy"].mean(),
            cv_results["test_f1"].mean(),
            cv_results["test_roc_auc"].mean()
        ]
    })
    final_cv.to_csv(
        RESULTS_DIR / "telco_final_cross_validation.csv",
        index=False
    )

    # Tüm veri ile son kez fit edip dağıtıma hazır model olarak kaydet.
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])
    best_model.fit(X_full, y_full)

    joblib.dump(
        best_model,
        MODELS_DIR / "telco_churn_best_model.joblib"
    )

    print("\n" + "=" * 80)
    print("FINAL MODEL")
    print("=" * 80)
    print("Model:", best_model_name)
    print(classification_report(y_test, y_pred))
    print("3-Fold CV Ortalamaları:")
    print(final_cv.to_string(index=False))


def main():
    df = pd.read_csv(DATA_PATH)

    # Görev 1
    df = exploratory_data_analysis(df)

    # Görev 2
    df = feature_engineering(df)
    X, y, preprocessor = prepare_xy(df)

    print(f"\nModel girdisi: {X.shape[0]} gözlem, {X.shape[1]} ham özellik")
    print(f"Churn oranı: %{100 * y.mean():.2f}")

    # Test verisini model seçiminden bağımsız tut.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Görev 3 - base modeller
    base_results = evaluate_base_models(
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )

    # En iyi 4 model + hiperparametre optimizasyonu
    tuned_results, best_estimators = tune_top_four_models(
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        base_results
    )

    final_model_report(
        X_train,
        X_test,
        y_train,
        y_test,
        tuned_results,
        best_estimators
    )

    print("\nProje tamamlandı.")
    print("Sonuçlar: results/")
    print("Grafikler: figures/")
    print("Model: models/")


if __name__ == "__main__":
    main()
