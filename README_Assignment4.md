# Assignment 4 — Diabetes Prediction using Regression & Classification

## Overview

This notebook performs **machine learning analysis on the Pima Indians Diabetes dataset**. It walks through the full ML pipeline: data loading, cleaning, feature selection, polynomial regression, correlation analysis, and logistic regression classification.

---

## Dataset

**File:** `diabetes.csv`  
**Description:** The Pima Indians Diabetes dataset containing medical diagnostic measurements used to predict whether a patient has diabetes.

| Feature | Description |
|---|---|
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/ml) |
| `BMI` | Body mass index (weight in kg / height in m²) |
| `DiabetesPedigreeFunction` | Diabetes likelihood based on family history |
| `Age` | Age in years |
| `Outcome` | Target variable — 1 (diabetic) or 0 (not diabetic) |

---

## Tasks

### Task 1 — Load Data
Reads the `diabetes.csv` file into a pandas DataFrame.

```python
df_diabetes = pd.read_csv('diabetes.csv')
```

---

### Task 2 — Data Cleaning
Removes rows where key medical measurements are zero (biologically impossible values) and fills any remaining missing values with column means.

```python
# Remove zero-value rows for critical features
df_diabetes = df_diabetes[
    (df_diabetes["Glucose"] != 0) &
    (df_diabetes["BloodPressure"] != 0) &
    (df_diabetes["SkinThickness"] != 0) &
    (df_diabetes["Insulin"] != 0) &
    (df_diabetes["BMI"] != 0)
]

# Fill any NaN values with column mean
df_diabetes.fillna(df_diabetes.mean(), inplace=True)
```

**Why this matters:** Zero values in medical fields like Glucose or BMI are invalid placeholders, not real readings. Keeping them would bias the model.

**Selected Features:**
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`

**Target:** `Outcome` (0 or 1)

**Train/Test Split:** 80% training, 20% testing (`random_state=42`)

---

### Task 3 — Polynomial Regression
Fits polynomial regression models of degrees **2, 3, and 5** and selects the best degree based on lowest RMSE (Root Mean Squared Error).

```
Degrees tested: [2, 3, 5]
Metric: RMSE (lower is better)
Best degree: selected automatically
```

A scatter plot is generated comparing **actual vs predicted** Outcome values against BMI using the best-degree polynomial model.

---

### Task 4 — Heatmap Correlation Analysis
Generates a **correlation heatmap** of all features in the cleaned dataset using seaborn's `cubehelix` colormap.

- Helps identify which features are strongly correlated with `Outcome`
- Useful for understanding multicollinearity between features

---

### Task 5 — Logistic Regression Classification
Applies **Logistic Regression** (with `liblinear` solver) using polynomial-transformed features at degrees 2, 3, and 5. Reports classification accuracy for each degree.

```
Best degree (from Task 3) → Logistic Regression → Accuracy
Degree 3                  → Logistic Regression → Accuracy
Degree 5                  → Logistic Regression → Accuracy
```

---

## Dependencies

Install all required libraries with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting regression results |
| `seaborn` | Heatmap visualization |
| `scikit-learn` | ML models, preprocessing, evaluation |

---

## How to Run

1. **Clone or download** this repository
2. Place `diabetes.csv` in the same directory as the notebook
3. Update the file path in Task 1 if needed:
   ```python
   df_diabetes = pd.read_csv('diabetes.csv')  # update path if necessary
   ```
4. Open the notebook:
   ```bash
   jupyter notebook Assignment4.ipynb
   ```
5. Run all cells: **Kernel → Restart & Run All**

---
