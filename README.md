# 🧠 Stroke Risk Prediction

## 📌 Project Overview

This project focuses on predicting the risk of stroke in patients using Machine Learning classification techniques on demographic, lifestyle, and clinical health indicators.

The project follows a complete, leakage-free Machine Learning workflow, including exploratory data analysis, class imbalance handling, domain-specific feature engineering, multi-model benchmarking with cross-validation, and decision threshold optimization to prioritize medical sensitivity.

The objective is to analyze the critical risk factors associated with stroke and build an optimized classification model capable of identifying high-risk individuals for early clinical screening.

---

## 🎯 Objectives

* Clean and preprocess the healthcare stroke dataset without data leakage
* Address severe class imbalance using SMOTE within cross-validation folds
* Create domain-informed engineered features to capture complex risk interactions
* Perform comprehensive Exploratory Data Analysis (EDA) and Multicollinearity (VIF) checks
* Train and evaluate multiple machine learning classifiers
* Benchmark models using stratified 5-fold cross-validation
* Evaluate precision-recall trade-offs and tune classification decision thresholds
* Select and evaluate the best-performing model on an unseen holdout test set

---

## 📊 Dataset

The dataset contains clinical and lifestyle attributes of patients used to determine stroke susceptibility.

The dataset contains:

* **4,981 observations**
* **11 features**

### Main Features

| Feature             | Description                                                            |
| ------------------- | ---------------------------------------------------------------------- |
| `gender`            | Gender of the patient (Male, Female)                                   |
| `age`               | Age of the patient                                                     |
| `hypertension`      | 0 if patient does not have hypertension, 1 if patient has hypertension |
| `heart_disease`     | 0 if patient has no heart disease, 1 if patient has heart disease      |
| `ever_married`      | Marital status (Yes, No)                                               |
| `work_type`         | Employment category (Private, Self-employed, Govt_job, children)       |
| `Residence_type`    | Living environment (Urban, Rural)                                      |
| `avg_glucose_level` | Average blood glucose level                                            |
| `bmi`               | Body Mass Index                                                        |
| `smoking_status`    | Smoking history (never smoked, formerly smoked, smokes, Unknown)       |
| `stroke`            | Stroke occurrence indicator                                            |

### Target Variable

The target variable is:

`stroke` (0 = No Stroke, 1 = Stroke)

---

## 🧹 Data Cleaning & Preprocessing

The raw dataset was cleaned and prepared using structured Scikit-Learn transformers.

### 1. Identifier & Anomaly Removal

* Removed redundant tracking columns (`id`).
* Removed rare noise categories in `gender` (e.g., `'Other'`) to ensure clean binary stratification.

### 2. Missing Value Imputation

* Imputed numerical features using `KNNImputer` to preserve multi-variable spatial relationships.

### 3. Categorical Encoding & Scaling

* Categorical features were one-hot encoded using `OneHotEncoder(drop='first', handle_unknown='ignore')`.
* Numerical variables were scaled using `StandardScaler`.

### 4. Data Leakage Control

* Integrated `imblearn.pipeline.Pipeline` to ensure that imputation, scaling, and SMOTE oversampling were fitted strictly on training folds and never leaked into validation folds.

---

## 🔎 Exploratory Data Analysis

Exploratory analysis was conducted to uncover significant patterns and statistical distributions.

### Severe Class Imbalance

Non-stroke cases account for **95.02% (4,733 records)**, while stroke cases represent only **4.98% (248 records)**, presenting a **1:19 imbalance ratio**.

### Key Predictors

`age` showed the strongest positive correlation with stroke (**r = 0.246**), followed by:

* `heart_disease`: **r = 0.135**
* `avg_glucose_level`: **r = 0.133**
* `hypertension`: **r = 0.132**

### Distribution Profiles

* `avg_glucose_level` is heavily right-skewed with a skewness of **1.59**.
* `age` is approximately symmetric with a skewness of **-0.14**.
* `bmi` is approximately symmetric with a skewness of **0.37**.

### Multicollinearity Check

Predictor Variance Inflation Factors (VIF) were all below **3.3**, indicating no detrimental multicollinearity among the features.

---

## ⚙️ Feature Engineering

To enhance predictive capability, domain-specific features were engineered:

### `glucose_bmi_ratio`

Captures the interaction between metabolic and physical health profiles.

### `health_risk_score`

A weighted composite index reflecting cardiovascular and age-related risk factors.

### `age_group`

Discretized age brackets:

* `young`
* `adult`
* `middle`
* `senior`
* `elderly`

This feature helps capture potential non-linear relationships between age and stroke risk.

---

## 🤖 Machine Learning Models

Multiple classification algorithms integrated with SMOTE within stratified 5-fold cross-validation were benchmarked:

1. Logistic Regression
2. Random Forest Classifier
3. Extra Trees Classifier
4. HistGradientBoosting Classifier

---

## 📈 Model Evaluation

Models were evaluated using cross-validated metrics suitable for imbalanced medical classification:

* **ROC-AUC**
* **Recall (Sensitivity)**
* **F1-Score**

### Model Comparison — 5-Fold Stratified Cross-Validation

| Model                  |         CV ROC-AUC |          CV Recall |       CV F1-Score |
| ---------------------- | -----------------: | -----------------: | ----------------: |
| 🥇 Logistic Regression | **83.90% ± 2.43%** | **80.33% ± 8.07%** |     0.230 ± 0.019 |
| Extra Trees            |     82.88% ± 2.24% |     72.72% ± 8.78% | **0.246 ± 0.027** |
| Random Forest          |     82.16% ± 2.06% |     58.15% ± 8.64% |     0.242 ± 0.032 |
| HistGradientBoosting   |     80.89% ± 1.81% |     37.36% ± 3.14% |     0.219 ± 0.018 |

**Logistic Regression** achieved the highest cross-validated ROC-AUC and recall, making it the most reliable baseline for high-sensitivity screening.

---

## 🏆 Final Model Performance & Threshold Tuning

On the unseen holdout test set containing **997 samples and 50 positive stroke cases**, **Logistic Regression** achieved an overall **ROC-AUC of 0.849**.

### Decision Threshold Optimization

The default classification threshold of 0.50 was compared with alternative thresholds to study the trade-off between sensitivity and false positives.

| Threshold | True Positives (TP) | False Negatives (FN) | False Positives (FP) |    Recall | Clinical Utility                                        |
| :-------: | ------------------: | -------------------: | -------------------: | --------: | ------------------------------------------------------- |
|  **0.35** |                  45 |                    5 |                  357 | **90.0%** | **High-Sensitivity Screening** — minimizes missed cases |
|  **0.45** |                  44 |                    6 |                  267 | **88.0%** | Balanced Recall/Precision trade-off                     |
|  **0.50** |                  42 |                    8 |                  239 | **84.0%** | Default Classification Baseline                         |
|  **0.55** |                  37 |                   13 |                  203 | **74.0%** | Moderate False Alarm Reduction                          |
|  **0.65** |                  29 |                   21 |                  150 | **58.0%** | Conservative High-Specificity Mode                      |

Lowering the decision threshold to **0.35** enables the model to capture **90.0% of positive stroke cases**, with only **5 cases missed** in the holdout test set.

---

## 💡 Key Findings

* Clinical and demographic indicators such as **age, heart disease, hypertension, and glucose levels** are among the strongest risk markers.
* Standard accuracy is misleading for severe class imbalance. With an approximately **1:19 imbalance ratio**, evaluation should prioritize **ROC-AUC, Recall, Precision, and F1-Score**.
* Applying **SMOTE within imbalanced-learn pipelines** helps prevent validation-data contamination.
* Decision threshold optimization allows the operational sensitivity of the model to be adjusted according to the relative cost of false negatives and false positives.
* **Logistic Regression** provided the strongest overall cross-validation performance for the project's high-sensitivity screening objective.

> **Note:** This project is intended for educational and research purposes. The model should not be used as a standalone medical diagnostic tool. Clinical decisions require evaluation by qualified healthcare professionals.

---

## 🛠️ Technologies & Libraries

### Programming Language

* Python

### Libraries

* NumPy
* Pandas
* Matplotlib
* Seaborn
* Statsmodels
* Scikit-Learn
* Imbalanced-Learn (`imblearn`)

### Machine Learning Techniques

* Logistic Regression
* Random Forest Classification
* Extra Trees Classification
* HistGradientBoosting Classification
* SMOTE Resampling
* Stratified K-Fold Cross-Validation
* Decision Threshold Tuning

### Evaluation Metrics

* ROC-AUC
* Recall (Sensitivity)
* Precision
* F1-Score
* Confusion Matrix

---

## 🔄 Project Workflow

```text
Raw Dataset
    ↓
Data Inspection & Anomaly Removal
    ↓
Target Imbalance Assessment (1:19 Ratio)
    ↓
Exploratory Data Analysis (Univariate & Bivariate)
    ↓
Multicollinearity Analysis (VIF)
    ↓
Domain Feature Engineering
    ↓
Stratified Train-Test Split (80/20)
    ↓
Leakage-Free ImbPipeline
(Imputer + Scaler + Encoder + SMOTE)
    ↓
Model Training & 5-Fold Stratified Cross-Validation
    ↓
Model Benchmarking & Selection
    ↓
Holdout Test Set Evaluation
    ↓
Decision Threshold Tuning
```

---

## 📁 Project Structure

```text
Healthcare-Stroke-Prediction/
│
├── Brain_stroke_prediction.ipynb
├── brain_stroke.csv
├── README.md
```

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Healthcare-Stroke-Prediction
```

### 2. Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn statsmodels scikit-learn imbalanced-learn
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook Brain_stroke_prediction.ipynb
```

### 4. Run the Notebook

Execute the notebook cells sequentially to reproduce:

* Data preprocessing
* Exploratory data analysis
* Feature engineering
* VIF analysis
* SMOTE-based training
* Cross-validation
* Model comparison
* Holdout evaluation
* Threshold optimization

---

## 📌 Conclusion

This project demonstrates a complete machine learning pipeline for stroke-risk prediction under severe class imbalance.

Among the evaluated models, **Logistic Regression** achieved the strongest cross-validated ROC-AUC (**83.90%**) and recall (**80.33%**). On the unseen holdout test set, it achieved a ROC-AUC of **0.849**.

Threshold optimization further demonstrated that reducing the classification threshold from **0.50 to 0.35** increased recall from **84.0% to 90.0%**, making the model more suitable for a high-sensitivity screening scenario where minimizing missed stroke cases is prioritized.

Overall, the project highlights the importance of **leakage-free preprocessing, class-imbalance handling, domain-informed feature engineering, appropriate evaluation metrics, and decision-threshold optimization** when developing machine learning models for healthcare applications.
