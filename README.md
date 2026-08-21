# 🧠 Stroke Risk Prediction

## 📌 Project Overview

This project focuses on predicting the risk of stroke in patients using Machine Learning classification techniques on demographic, lifestyle, and clinical health indicators[cite: 1].

The project follows a complete, leakage-free Machine Learning workflow, including exploratory data analysis, class imbalance handling, domain-specific feature engineering, multi-model benchmarking with cross-validation, and decision threshold optimization to prioritize medical sensitivity.

The objective is to analyze the critical risk factors associated with stroke and build an optimized classification model capable of identifying high-risk individuals for early clinical screening.

---

## 🎯 Objectives

- Clean and preprocess the healthcare stroke dataset without data leakage
- Address severe class imbalance using SMOTE within cross-validation folds
- Create domain-informed engineered features to capture complex risk interactions
- Perform comprehensive Exploratory Data Analysis (EDA) and Multicollinearity (VIF) checks
- Train and evaluate multiple machine learning classifiers
- Benchmark models using stratified 5-fold cross-validation
- Evaluate precision-recall trade-offs and tune classification decision thresholds
- Select and evaluate the best-performing model on an unseen holdout test set

---

## 📊 Dataset

The dataset contains clinical and lifestyle attributes of patients used to determine stroke susceptibility.

The dataset contains:

- **4,981 observations**
- **11 features**

### Main Features

| Feature | Description |
|---|---|
| `gender` | Gender of the patient (Male, Female)[cite: 1] |
| `age` | Age of the patient[cite: 1] |
| `hypertension` | 0 if patient does not have hypertension, 1 if patient has hypertension[cite: 1] |
| `heart_disease` | 0 if patient has no heart disease, 1 if patient has heart disease[cite: 1] |
| `ever_married` | Marital status (Yes, No)[cite: 1] |
| `work_type` | Employment category (Private, Self-employed, Govt_job, children)[cite: 1] |
| `Residence_type` | Living environment (Urban, Rural)[cite: 1] |
| `avg_glucose_level` | Average blood glucose level[cite: 1] |
| `bmi` | Body Mass Index[cite: 1] |
| `smoking_status` | Smoking history (never smoked, formerly smoked, smokes, Unknown)[cite: 1] |
| `stroke` | Stroke occurrence indicator[cite: 1] |

### Target Variable

The target variable is[cite: 1]:

`stroke` (0 = No Stroke, 1 = Stroke)[cite: 1, 2]

---

## 🧹 Data Cleaning & Preprocessing

The raw dataset was cleaned and prepared using structured Scikit-Learn transformers[cite: 1].

### 1. Identifier & Anomaly Removal

- Removed redundant tracking columns (`id`)[cite: 1].
- Removed rare noise categories in `gender` (e.g., `'Other'`) to ensure clean binary stratification[cite: 1, 2].

### 2. Missing Value Imputation

- Imputed numerical features using `KNNImputer` to preserve multi-variable spatial relationships[cite: 1, 2].

### 3. Categorical Encoding & Scaling

- Categorical features were one-hot encoded using `OneHotEncoder(drop='first', handle_unknown='ignore')`[cite: 1, 2].
- Numerical variables were scaled using `StandardScaler`[cite: 1, 2].

### 4. Data Leakage Control

- Integrated `imblearn.pipeline.Pipeline` to ensure that imputation, scaling, and SMOTE oversampling were fitted strictly on training folds and never leaked into validation folds[cite: 1, 2].

---

## 🔎 Exploratory Data Analysis

Exploratory analysis was conducted to uncover significant patterns and statistical distributions[cite: 1, 2]:

- **Severe Imbalance**: Non-stroke cases account for **95.02% (4,733 records)**, while stroke cases represent only **4.98% (248 records)**, presenting a **1:19 imbalance ratio**[cite: 1, 2].
- **Key Predictors**: `age` showed the strongest positive correlation with stroke ($r = 0.246$)[cite: 2], followed by `heart_disease` ($r = 0.135$)[cite: 2], `avg_glucose_level` ($r = 0.133$)[cite: 2], and `hypertension` ($r = 0.132$)[cite: 2].
- **Distribution Profiles**: `avg_glucose_level` is heavily right-skewed (skewness: $1.59$)[cite: 2], whereas `age` (skewness: $-0.14$) and `bmi` (skewness: $0.37$) are near-symmetric[cite: 2].
- **Multicollinearity Check**: Predictor Variance Inflation Factors (VIF) were all below $3.3$, confirming no detrimental multicollinearity among features[cite: 2].

---

## ⚙️ Feature Engineering

To enhance predictive capability, domain-specific features were engineered[cite: 2]:

- `glucose_bmi_ratio`: Captures interaction between metabolic and physical health profiles[cite: 2].
- `health_risk_score`: A weighted composite index reflecting cardiovascular and age-related risk factors[cite: 2].
- `age_group`: Discretized age brackets (`young`, `adult`, `middle`, `senior`, `elderly`) to capture non-linear age dynamics[cite: 2].

---

## 🤖 Machine Learning Models

Multiple classification algorithms integrated with SMOTE within stratified 5-fold cross-validation were benchmarked[cite: 1, 2]:

1. Logistic Regression[cite: 1, 2]
2. Random Forest Classifier[cite: 1, 2]
3. Extra Trees Classifier[cite: 1, 2]
4. HistGradientBoosting Classifier[cite: 1, 2]

---

## 📈 Model Evaluation

Models were evaluated using cross-validated metrics suitable for imbalanced medical classification[cite: 1, 2]:

- **ROC-AUC**[cite: 1, 2]
- **Recall (Sensitivity)**[cite: 1, 2]
- **F1-Score**[cite: 1, 2]

### Model Comparison (5-Fold Stratified Cross-Validation)

| Model | CV ROC-AUC | CV Recall | CV F1-Score |
|---|---:|---:|---:|
| 🥇 Logistic Regression | **83.90% ± 2.43%**[cite: 2] | **80.33% ± 8.07%**[cite: 2] | 0.230 ± 0.019[cite: 2] |
| Extra Trees | 82.88% ± 2.24%[cite: 2] | 72.72% ± 8.78%[cite: 2] | **0.246 ± 0.027**[cite: 2] |
| Random Forest | 82.16% ± 2.06%[cite: 2] | 58.15% ± 8.64%[cite: 2] | 0.242 ± 0.032[cite: 2] |
| HistGradientBoosting | 80.89% ± 1.81%[cite: 2] | 37.36% ± 3.14%[cite: 2] | 0.219 ± 0.018[cite: 2] |

**Logistic Regression** achieved the highest cross-validated ROC-AUC and recall, making it the most reliable baseline for high-sensitivity screening[cite: 2].

---

## 🏆 Final Model Performance & Threshold Tuning

On the unseen holdout test set (997 samples, 50 positive stroke cases), **Logistic Regression** achieved an overall **ROC-AUC of 0.849**[cite: 2].

### Decision Threshold Optimization (Logistic Regression)

| Threshold | True Positives (TP) | False Negatives (FN) | False Positives (FP) | Recall | Clinical Utility |
|:---:|:---:|:---:|:---:|:---:|---|
| **0.35** | 45[cite: 2] | 5[cite: 2] | 357[cite: 2] | **90.0%**[cite: 2] | **High-Sensitivity Screening** (minimizes missed cases)[cite: 2] |
| **0.45** | 44[cite: 2] | 6[cite: 2] | 267[cite: 2] | **88.0%**[cite: 2] | Balanced Recall/Precision trade-off[cite: 2] |
| **0.50** | 42[cite: 2] | 8[cite: 2] | 239[cite: 2] | **84.0%**[cite: 2] | Default Classification Baseline[cite: 2] |
| **0.55** | 37[cite: 2] | 13[cite: 2] | 203[cite: 2] | **74.0%**[cite: 2] | Moderate False Alarm Reduction[cite: 2] |
| **0.65** | 29[cite: 2] | 21[cite: 2] | 150[cite: 2] | **58.0%**[cite: 2] | Conservative High-Specificity Mode[cite: 2] |

Lowering the decision threshold to **0.35** enables capturing **90.0% of positive stroke cases** (only 5 missed cases)[cite: 2].

---

## 💡 Key Findings

- Clinical and demographic indicators like **age, heart disease, hypertension, and glucose levels** are the strongest risk markers[cite: 2].
- Standard accuracy is misleading for severe class imbalances (1:19); evaluation must prioritize **ROC-AUC, Recall, and Precision-Recall dynamics**[cite: 1, 2].
- Applying **SMOTE within imbalanced-learn pipelines** prevents validation data contamination[cite: 1, 2].
- Decision threshold optimization allows adjusting the operational sensitivity based on the clinical cost of false negatives vs. false positives[cite: 1, 2].

---

## 🛠️ Technologies & Libraries

### Programming Language

- Python[cite: 1]

### Libraries

- NumPy[cite: 1]
- Pandas[cite: 1]
- Matplotlib[cite: 1]
- Seaborn[cite: 1]
- Statsmodels[cite: 1]
- Scikit-Learn[cite: 1]
- Imbalanced-Learn (`imblearn`)[cite: 1]

### Machine Learning Techniques

- Logistic Regression[cite: 1, 2]
- Random Forest Classification[cite: 1, 2]
- Extra Trees Classification[cite: 1, 2]
- HistGradientBoosting Classification[cite: 1, 2]
- SMOTE Resampling[cite: 1, 2]
- Stratified K-Fold Cross-Validation[cite: 1, 2]
- Decision Threshold Tuning[cite: 1, 2]

### Evaluation Metrics

- ROC-AUC[cite: 1, 2]
- Recall (Sensitivity)[cite: 1, 2]
- Precision & F1-Score[cite: 1, 2]
- Confusion Matrix[cite: 1, 2]

---

## 🔄 Project Workflow

Raw Dataset[cite: 1]  
↓  
Data Inspection & Anomaly Removal[cite: 1]  
↓  
Target Imbalance Assessment (1:19 Ratio)[cite: 1, 2]  
↓  
Exploratory Data Analysis (Univariate & Bivariate)[cite: 1, 2]  
↓  
Multicollinearity Analysis (VIF)[cite: 1, 2]  
↓  
Domain Feature Engineering[cite: 2]  
↓  
Stratified Train-Test Split (80/20)[cite: 2]  
↓  
Leakage-Free ImbPipeline (Imputer + Scaler + Encoder + SMOTE)[cite: 1, 2]  
↓  
Model Training & 5-Fold Stratified Cross-Validation[cite: 1, 2]  
↓  
Model Benchmarking & Selection[cite: 2]  
↓  
Holdout Test Set Evaluation[cite: 2]  
↓  
Decision Threshold Tuning[cite: 2]

---

## 📁 Project Structure

```text
Healthcare-Stroke-Prediction/
│
├── Brain_stroke_prediction.ipynb
├── brain_stroke.csv
├── README.md
