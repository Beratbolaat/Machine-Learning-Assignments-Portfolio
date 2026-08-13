"""
Sınıflandırma Modeli Değerlendirme

Görev 1:
- Eşik değerini 0.5 alarak confusion matrix oluştur.
- Accuracy, Recall, Precision ve F1 hesapla.

Görev 2:
- Fraud problemi için verilen confusion matrix üzerinden metrikleri hesapla.
- Accuracy'nin neden yanıltıcı olabileceğini yorumla.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------------------
# GÖREV 1
# -------------------------------------------------------------------
y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])

y_prob = np.array([
    0.70, 0.80, 0.65, 0.90, 0.45,
    0.50, 0.55, 0.35, 0.40, 0.25
])

threshold = 0.50

# 0.50 ve üzeri Churn (1)
y_pred = (y_prob >= threshold).astype(int)

cm_task1 = confusion_matrix(y_true, y_pred)

task1_metrics = {
    "threshold": threshold,
    "accuracy": accuracy_score(y_true, y_pred),
    "recall": recall_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred),
    "f1": f1_score(y_true, y_pred),
    "TN": int(cm_task1[0, 0]),
    "FP": int(cm_task1[0, 1]),
    "FN": int(cm_task1[1, 0]),
    "TP": int(cm_task1[1, 1]),
}

task1_table = pd.DataFrame({
    "Gercek_Deger": y_true,
    "Olasilik": y_prob,
    "Tahmin": y_pred
})

task1_table.to_csv(RESULTS_DIR / "classification_task1_predictions.csv", index=False)

# -------------------------------------------------------------------
# GÖREV 2
# -------------------------------------------------------------------
# Verilen confusion matrix:
#
#                     Model Tahmini
#                  Fraud(1)  Non-Fraud(0)
# Gerçek Fraud(1)       5          5
# Gerçek Non-Fraud(0)  90        900

TP = 5
FN = 5
FP = 90
TN = 900

accuracy_task2 = (TP + TN) / (TP + TN + FP + FN)
recall_task2 = TP / (TP + FN)
precision_task2 = TP / (TP + FP)
f1_task2 = 2 * precision_task2 * recall_task2 / (precision_task2 + recall_task2)

task2_metrics = {
    "accuracy": accuracy_task2,
    "recall": recall_task2,
    "precision": precision_task2,
    "f1": f1_task2,
    "TN": TN,
    "FP": FP,
    "FN": FN,
    "TP": TP,
    "yorum": (
        "Accuracy %90.5 görünmesine rağmen model dolandırıcılık işlemlerinin "
        "yalnızca yarısını yakalıyor ve Fraud tahminlerinin çok büyük bölümü yanlış. "
        "Veri dengesiz olduğu için accuracy tek başına model başarısını temsil etmiyor."
    )
}

with open(RESULTS_DIR / "classification_metrics.json", "w", encoding="utf-8") as f:
    json.dump(
        {"gorev_1": task1_metrics, "gorev_2": task2_metrics},
        f,
        ensure_ascii=False,
        indent=4
    )

print("=" * 70)
print("SINIFLANDIRMA MODELİ DEĞERLENDİRME - GÖREV 1")
print("=" * 70)
print("Confusion Matrix:")
print(cm_task1)
print(f"\nAccuracy : {task1_metrics['accuracy']:.4f}")
print(f"Recall   : {task1_metrics['recall']:.4f}")
print(f"Precision: {task1_metrics['precision']:.4f}")
print(f"F1 Score : {task1_metrics['f1']:.4f}")

print("\n" + "=" * 70)
print("SINIFLANDIRMA MODELİ DEĞERLENDİRME - GÖREV 2")
print("=" * 70)
print(f"Accuracy : {accuracy_task2:.4f}")
print(f"Recall   : {recall_task2:.4f}")
print(f"Precision: {precision_task2:.4f}")
print(f"F1 Score : {f1_task2:.4f}")
print("\nYorum:")
print(task2_metrics["yorum"])
