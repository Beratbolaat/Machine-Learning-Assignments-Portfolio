"""
Regression Modelleri için Hata Değerlendirme

Görev:
1) Bias = 275 ve Weight = 90 için doğrusal regresyon denklemini oluştur.
2) Tüm deneyim yılları için maaş tahmini üret.
3) MSE, RMSE ve MAE değerlerini hesapla.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Verilen veri
experience = np.array([5, 7, 3, 3, 2, 7, 3, 10, 6, 4, 8, 1, 1, 9, 1], dtype=float)
salary = np.array([600, 900, 550, 500, 400, 950, 540, 1200, 900, 550, 1100, 460, 400, 1000, 380],
                  dtype=float)

# Model parametreleri
bias = 275
weight = 90

# y' = b + wx
salary_pred = bias + weight * experience

# Hatalar
error = salary - salary_pred
squared_error = error ** 2
absolute_error = np.abs(error)

# Başarı metrikleri
mse = mean_squared_error(salary, salary_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(salary, salary_pred)

results = pd.DataFrame({
    "Deneyim_Yili_x": experience.astype(int),
    "Maas_y": salary.astype(int),
    "Maas_Tahmini_y_hat": salary_pred.astype(int),
    "Hata_y_minus_y_hat": error.astype(int),
    "Hata_Karesi": squared_error.astype(int),
    "Mutlak_Hata": absolute_error.astype(int)
})

summary = pd.DataFrame({
    "Metrik": ["Model Denklemi", "MSE", "RMSE", "MAE"],
    "Deger": [
        f"y_hat = {bias} + {weight}x",
        round(mse, 4),
        round(rmse, 4),
        round(mae, 4)
    ]
})

results.to_csv(RESULTS_DIR / "regression_error_table.csv", index=False)
summary.to_csv(RESULTS_DIR / "regression_metrics.csv", index=False)

print("=" * 70)
print("REGRESYON HATA DEĞERLENDİRME")
print("=" * 70)
print(f"Model denklemi: y_hat = {bias} + {weight}x\n")
print(results.to_string(index=False))
print("\nMSE :", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("MAE :", round(mae, 4))
