# 🧠 Stroke Risk Predictor

A full machine learning pipeline for predicting stroke risk in patients, built on the Healthcare Stroke Dataset. The project covers everything from raw data cleaning to a working desktop GUI app.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
  - [1. Preprocessing](#1-preprocessing)
  - [2. Visualization](#2-visualization)
  - [3. Clustering](#3-clustering)
  - [4. Classification](#4-classification)
- [Results](#results)
- [GUI Application](#gui-application)
- [Installation](#installation)
- [Usage](#usage)

---

## Overview

Stroke is one of the leading causes of death and disability worldwide. This project uses supervised and unsupervised machine learning to analyze patient data and predict whether a patient is at risk of having a stroke.

The main challenge: the dataset is **heavily imbalanced** — only ~5% of patients had a stroke. This required careful handling throughout the entire pipeline.

---

## Dataset

| Property | Value |
|---|---|
| Source | Kaggle — Healthcare Stroke Dataset |
| File | `healthcare-dataset-stroke-data.csv` |
| Rows | 5,110 patients |
| Target column | `stroke` (0 = No, 1 = Yes) |
| Class balance | ~95% No stroke / ~5% Stroke |

**Features used:**

| Column | Type | Description |
|---|---|---|
| `age` | Numeric | Patient age |
| `gender` | Categorical | Male / Female |
| `hypertension` | Binary | 0 = No, 1 = Yes |
| `heart_disease` | Binary | 0 = No, 1 = Yes |
| `ever_married` | Categorical | Yes / No |
| `work_type` | Categorical | Private, Govt, Self-employed, etc. |
| `Residence_type` | Categorical | Urban / Rural |
| `avg_glucose_level` | Numeric | Average blood glucose (mg/dL) |
| `bmi` | Numeric | Body Mass Index |
| `smoking_status` | Categorical | Never, formerly, currently smokes |

---

## Project Structure

```
stroke-predictor/
│
├── healthcare-dataset-stroke-data.csv   # Dataset
├── Ai_Project.ipynb                     # Full notebook
├── stroke_predictor_gui.py              # Desktop GUI app
└── README.md
```

---

## Pipeline

### 1. Preprocessing

- **Missing values:** `bmi` filled with column mean; rows with missing `stroke` dropped
- **Outliers:** IQR method applied to `avg_glucose_level` and `bmi` — values clipped to [Q1 − 1.5×IQR, Q3 + 1.5×IQR]
- **Gender fix:** The rare `"Other"` category replaced with the column mode
- **Encoding:** `LabelEncoder` applied to all categorical columns
- **Scaling:** `MinMaxScaler` applied to `age`, `avg_glucose_level`, `bmi`

### 2. Visualization

- Distribution plots for all numerical features
- Count plots for all categorical features
- Pie chart for stroke class distribution
- Box plots by gender and work type
- Correlation heatmap (30×30)

### 3. Clustering

Two unsupervised algorithms were applied to explore the data structure:

**K-Means**
- Optimal `k = 4` selected via the Elbow method
- Clusters visualized in 2D using PCA

**DBSCAN**
- Optimal `eps` selected by plotting outlier percentage vs eps values
- Final params: `eps=0.5`, `min_samples=10`
- Results visualized on PCA components

### 4. Classification

Six classifiers were trained and evaluated with `test_size=0.2`, `random_state=42`:

| Model | Key Parameters | Imbalance Handling |
|---|---|---|
| Logistic Regression | `C=1`, `max_iter=1000` | `class_weight='balanced'` |
| KNN | `k=12`, `weights='uniform'` | — |
| SVM | `kernel='rbf'`, `C=50` | `class_weight='balanced'` |
| Decision Tree | `criterion='entropy'`, `max_depth=6` | — |
| Random Forest | `n_estimators=20` + GridSearchCV | — |
| XGBoost | `scale_pos_weight=ratio` | `scale_pos_weight` |

All models evaluated using: **Accuracy, Precision, Recall, F1-score, Confusion Matrix**

---

## Results

> Full classification reports are available inside the notebook.

The most important metric here is **Recall for the stroke class (label=1)** — missing a true stroke case is far more costly than a false alarm.

Models using `class_weight='balanced'` or `scale_pos_weight` showed significantly better recall on the minority class compared to default settings.

---

## GUI Application

The `stroke_predictor_gui.py` desktop app provides a point-and-click interface for the full prediction workflow.

**Workflow:**

```
Load CSV  →  Auto feature selection (SelectKBest, k=5)
          →  Choose model
          →  Train
          →  Enter patient data
          →  Get prediction + probability
```

**Features:**
- Supports all 6 models via radio buttons
- Automatically selects the top 5 most predictive features using ANOVA F-test
- Shows test accuracy after training
- Color-coded result: 🟢 Low risk / 🔴 High risk with probability

**Screenshot placeholder:**
> *(Add a screenshot of the running app here)*

---

## Installation

```bash
# Clone the repo
git clone https://github.com/Anas-Alaa13/stroke-predictor.git
cd stroke-predictor

# Install dependencies
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

---

## Usage

**Run the notebook:**
```bash
jupyter notebook Ai_Project.ipynb
```

**Run the GUI app:**
```bash
python stroke_predictor_gui.py
```

Then:
1. Click **Browse CSV file** and select `healthcare-dataset-stroke-data.csv`
2. Choose a model from the options
3. Click **Train model**
4. Fill in the patient fields
5. Click **Predict stroke risk**

---



