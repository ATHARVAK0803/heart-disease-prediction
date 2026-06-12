# Heart Disease Prediction
> Predicting the presence of heart disease using clinical patient data with Machine Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)
![Pandas](https://img.shields.io/badge/Pandas-1.3+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Overview

This project builds a machine learning pipeline to predict whether a patient has heart disease based on 13 clinical features. The dataset contains 1,025 patient records from the UCI Heart Disease Dataset (via Kaggle).

The final model — a **Random Forest Classifier** — achieves **87.32% accuracy** and a **0.962 AUC score**, correctly identifying 94% of disease patients.

---

## Results

| Model | Accuracy | AUC Score |
|---|---|---|
| Logistic Regression | 79.51% | 0.879 |
| Decision Tree | 84.39% | 0.909 |
| **Random Forest** | **87.32%** | **0.962** |

---

## Key Findings

- **Chest pain type** is the single strongest predictor of heart disease (16.45% importance)
- **Cholesterol** — commonly assumed to be the main indicator — ranked 9th out of 13 features (only 4.36% importance)
- The model achieves **94% recall** on disease patients, catching 97 out of 103 sick patients
- **Overfitting** was detected and fixed using `max_depth=5` regularization — initial accuracy was 98.54% which was a red flag
- Dataset is well balanced (51.3% disease vs 48.7% no disease) — no oversampling needed

---

## Feature Importance

| Rank | Feature | Importance | Description |
|---|---|---|---|
| 1 | cp | 16.45% | Chest pain type |
| 2 | thal | 14.73% | Thalassemia type |
| 3 | ca | 14.62% | Major vessels count |
| 4 | oldpeak | 12.99% | ST depression |
| 5 | thalach | 11.18% | Max heart rate |
| 9 | chol | 4.36% | Cholesterol (surprisingly weak) |

---

## Dataset

- **Source:** UCI Heart Disease Dataset via [Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- **Rows:** 1,025 patients
- **Features:** 13 clinical features + 1 target column
- **Target:** 0 = No Disease, 1 = Disease
- **Missing values:** None

### Feature Description

| Feature | Description |
|---|---|
| age | Age in years |
| sex | 1 = Male, 0 = Female |
| cp | Chest pain type (0–3) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression induced by exercise |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels (0–3) |
| thal | Thalassemia type |

---

## Project Structure

```
heart-disease-prediction/
│
├── heart_disease_prediction.ipynb   # Main notebook
├── heart.csv                        # Dataset
├── README.md                        # This file
│
└── images/
    ├── target_distribution.png
    ├── age_analysis.png
    ├── gender_analysis.png
    ├── chest_pain_analysis.png
    ├── correlation_heatmap.png
    ├── key_features.png
    ├── model_evaluation.png
    ├── feature_importance.png
    └── model_comparison.png
```

---

## Notebook Structure

The notebook is organized into clear sections:

1. **Library Imports** — pandas, numpy, matplotlib, seaborn, scikit-learn
2. **Data Loading** — load and first look at the dataset
3. **Data Understanding** — dtypes, missing values, statistics
4. **EDA** — target distribution, age, gender, chest pain, correlation heatmap
5. **Preprocessing** — train/test split, StandardScaler
6. **Model Training** — Logistic Regression, Decision Tree, Random Forest
7. **Evaluation** — confusion matrix, classification report, ROC-AUC
8. **Feature Importance** — which features drive predictions
9. **Model Comparison** — side by side performance summary
10. **Conclusion** — insights, challenges, future improvements

---

## How to Run

1. Clone the repository
```bash
git clone https://github.com/ATHARVAK0803/heart-disease-prediction.git
cd heart-disease-prediction
```

2. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

3. Launch Jupyter Notebook
```bash
jupyter notebook
```

4. Open `heart_disease_prediction.ipynb` and run all cells

---

## Model Evaluation Details

```
Classification Report (Random Forest):

              precision    recall  f1-score   support
  No Disease       0.93      0.80      0.86       102
     Disease       0.83      0.94      0.88       103
    accuracy                           0.87       205

ROC-AUC Score: 0.962
```

**Why recall matters here:** In medical diagnosis, missing a sick patient (false negative) is far more dangerous than a false alarm. The model's 94% recall on disease patients means it correctly identifies 97 out of 103 sick patients.

---

## Challenges & Solutions

| Challenge | Solution |
|---|---|
| Overfitting (98.54% initial accuracy) | Added `max_depth=5` regularization |
| Data leakage risk | Fit StandardScaler on train data only |
| Misleading accuracy metric | Used recall and AUC as primary metrics |

---

## Future Improvements

- Try XGBoost and SVM for potentially higher accuracy
- Apply k-fold cross-validation for more robust evaluation
- Collect more female patient data to reduce gender imbalance
- Deploy as a web app using Flask or Streamlit
- Try feature engineering — combine related clinical features

---

## Tech Stack

- **Language:** Python 3.8+
- **Data:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Environment:** Jupyter Notebook

---

## Author

**Atharva Kulkarni**  
[GitHub](https://github.com/ATHARVAK0803)

---

## Acknowledgements

- Dataset sourced from [Kaggle — Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- Original data from UCI Machine Learning Repository
