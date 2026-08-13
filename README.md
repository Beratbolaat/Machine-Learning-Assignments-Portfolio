# Machine Learning Assignments Portfolio

Bu repository, makine öğrenmesi eğitiminde gerçekleştirilen üç uygulamayı tek bir GitHub projesi altında toplamaktadır.

## Proje İçeriği

### 1. Regression Error Evaluation
Verilen doğrusal regresyon denklemine göre maaş tahminleri oluşturulmuş ve model başarısı aşağıdaki hata metrikleri ile değerlendirilmiştir:

- MSE
- RMSE
- MAE

Model:

```text
y_hat = 275 + 90x
```

Hesaplanan sonuçlar:

| Metric | Result |
|---|---:|
| MSE | 4438.3333 |
| RMSE | 66.6208 |
| MAE | 54.3333 |

Kod:

```text
src/01_regression_error_evaluation.py
```

---

### 2. Classification Model Evaluation

#### Task 1 — Churn Classification

0.50 classification threshold kullanılmıştır.

Confusion matrix sonucu:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 3 | 1 |
| Actual 1 | 1 | 5 |

Metrikler:

| Metric | Result |
|---|---:|
| Accuracy | 0.8000 |
| Recall | 0.8333 |
| Precision | 0.8333 |
| F1 | 0.8333 |

#### Task 2 — Fraud Detection

Verilen confusion matrix:

| | Predicted Fraud | Predicted Non-Fraud |
|---|---:|---:|
| Actual Fraud | 5 | 5 |
| Actual Non-Fraud | 90 | 900 |

Metrikler:

| Metric | Result |
|---|---:|
| Accuracy | 0.9050 |
| Recall | 0.5000 |
| Precision | 0.0526 |
| F1 | 0.0952 |

Modelin accuracy değeri yüksek görünmesine rağmen fraud sınıfındaki performansı düşüktür. Bunun temel nedeni sınıfların ciddi biçimde dengesiz olmasıdır. Fraud problemi gibi kritik uygulamalarda yalnızca accuracy kullanmak yanıltıcıdır.

Kod:

```text
src/02_classification_model_evaluation.py
```

---

## 3. Telco Customer Churn Prediction

### Business Problem

Amaç, telekom şirketinden ayrılma ihtimali yüksek müşterileri makine öğrenmesi yöntemleri ile tahmin etmektir.

Veri seti:

- 7043 gözlem
- 21 orijinal değişken
- Hedef değişken: `Churn`

### Project Workflow

#### Exploratory Data Analysis

- Veri setine genel bakış
- Numerik / kategorik değişken analizi
- `TotalCharges` veri tipi probleminin düzeltilmesi
- Churn dağılımının incelenmesi
- Kategorik değişkenler ile hedef değişken analizi
- Aykırı değer kontrolü
- Eksik değer analizi

#### Feature Engineering

Projede aşağıdaki yeni değişkenler oluşturulmuştur:

- `NEW_TENURE_YEAR`
- `NEW_ENGAGED`
- `NEW_NO_PROTECTION`
- `NEW_YOUNG_NOT_ENGAGED`
- `NEW_TOTAL_SERVICES`
- `NEW_FLAG_ANY_STREAMING`
- `NEW_AUTO_PAYMENT`
- `NEW_AVG_CHARGES`
- `NEW_INCREASE`
- `NEW_AVG_SERVICE_FEE`

Veri hazırlama süreci `Pipeline` ve `ColumnTransformer` ile yapılmaktadır:

- Median imputation
- One-Hot Encoding
- StandardScaler

Bu yapı, veri ön işleme adımlarının çapraz doğrulama sürecinin içinde uygulanmasını sağlar.

### Models

Aşağıdaki sınıflandırma algoritmaları karşılaştırılmaktadır:

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Classifier
- Decision Tree (CART)
- Random Forest
- AdaBoost
- Gradient Boosting

Aday modeller önce stratified %80 eğitim / %20 test ayrımı üzerinde karşılaştırılır. En iyi 4 modelin hiperparametre optimizasyonu yalnızca eğitim verisi üzerinde 3-fold StratifiedKFold ve GridSearchCV ile yapılır. Final test verisi model seçiminden ayrı tutulur.

Değerlendirme metrikleri:

- Accuracy
- F1 Score
- ROC AUC

Ödev talebine uygun olarak modeller **Accuracy skoruna göre sıralanır ve en iyi 4 model otomatik olarak seçilir.**

Daha sonra bu dört model için `GridSearchCV` ile hiperparametre optimizasyonu yapılır. Seçilen final model ayrıca 3-fold cross-validation ile tekrar kontrol edilir. Seçilen final model ayrıca 3-fold cross-validation ile tekrar kontrol edilir.


### Doğrulanmış Telco Sonuçları

Proje tam veri seti üzerinde çalıştırılarak doğrulanmıştır.

| Model | Test Accuracy | F1 | ROC AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.8183 | 0.6179 | 0.8584 |
| Gradient Boosting | 0.8148 | 0.6145 | 0.8588 |
| SVC | 0.8062 | 0.5882 | 0.8106 |
| AdaBoost | 0.8055 | 0.6052 | 0.8528 |
| Random Forest | 0.8048 | 0.5926 | 0.8410 |
| KNN | 0.7779 | 0.5741 | 0.7967 |
| CART | 0.7204 | 0.4883 | 0.6517 |

Accuracy kriterine göre seçilen ve optimize edilen final model **Logistic Regression** olmuştur.

Final modelin 3-fold çapraz doğrulama ortalamaları:

- Accuracy: **0.8060**
- F1: **0.5931**
- ROC AUC: **0.8461**

### Outputs

Kod çalıştırıldığında aşağıdaki çıktılar otomatik oluşturulur:

```text
results/
├── telco_numeric_summary.csv
├── telco_churn_distribution.csv
├── telco_categorical_target_summary.csv
├── telco_outlier_check.csv
├── telco_missing_values.csv
├── telco_base_model_results.csv
├── telco_tuned_model_results.csv
├── telco_best_params.json
└── telco_final_classification_report.csv

figures/
├── churn_distribution.png
├── monthly_charges_vs_churn.png
└── final_confusion_matrix.png

models/
└── telco_churn_best_model.joblib
```

Ana kod:

```text
src/03_telco_churn_ml_project.py
```

---

## Repository Structure

```text
Machine_Learning_Assignments_Portfolio/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── src/
│   ├── 01_regression_error_evaluation.py
│   ├── 02_classification_model_evaluation.py
│   └── 03_telco_churn_ml_project.py
│
├── results/
├── figures/
├── run_all.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Repository'yi klonladıktan sonra:

```bash
pip install -r requirements.txt
```

Tüm çalışmaları çalıştırmak için:

```bash
python run_all.py
```

Sadece Telco Churn projesini çalıştırmak için:

```bash
python src/03_telco_churn_ml_project.py
```

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Machine Learning
- Feature Engineering
- Cross Validation
- Hyperparameter Optimization

## Notes

`customerID` benzersiz müşteri kimliği olduğu için model girdisinden çıkarılmıştır.

`TotalCharges` değişkenindeki boş değerler numerik dönüşüm sırasında eksik değer olarak yakalanmakta ve model pipeline'ı içerisinde median ile doldurulmaktadır.

Accuracy, ödevde model seçim metriği olarak kullanılmıştır. Bunun yanında model performansını daha sağlıklı değerlendirmek amacıyla F1 ve ROC AUC metrikleri de raporlanmaktadır.

## Veri Kullanımı

Regresyon ve sınıflandırma metrik ödevlerinde soru içinde verilen tüm gözlemler kullanılmıştır;
bu görevlerde ayrıca büyük bir veri setine ihtiyaç yoktur.

Telco Churn projesinde ise yalnızca ilgili `Telco-Customer-Churn.csv` veri seti kullanılır.
Diabetes, Titanic, Advertising, USArrests gibi ders içinde kullanılan diğer veri setleri bu projeye
gereksiz olduğu için repository'ye eklenmemiştir.

Modelleme sırasında 7043 gözlemin tamamı veri hazırlama kapsamındadır; model değerlendirmesinde
veri stratified train/test olarak ayrılır. Böylece test verisi eğitim sırasında görülmez ve
performans ölçümü daha güvenilir olur.
