# 🚢 Titanic Survival Prediction using Machine Learning

A comprehensive Machine Learning project benchmarking multiple classification algorithms to predict passenger survival on the Titanic. Built using Python, Pandas, Scikit-Learn, and Seaborn.

---

## 📌 Overview

The **Titanic - Machine Learning from Disaster** project aims to build a predictive model that answers the question: *"What sorts of people were more likely to survive?"* using passenger data (age, gender, socio-economic class, etc.).

This repository contains data cleaning, exploratory data analysis (EDA), feature encoding, normalization, model training, and performance benchmarking across multiple supervised machine learning models.

---

## 📊 Dataset & Features

The dataset is loaded directly via `seaborn` (`sns.load_dataset('titanic')`), containing 891 passenger records.

### Key Features Used:
- **`pclass`**: Passenger socio-economic class (1 = 1st, 2 = 2nd, 3 = 3rd)
- **`sex`**: Passenger gender (`0 = female`, `1 = male`)
- **`age`**: Age in years (mean imputed)
- **`sibsp`**: Number of siblings/spouses aboard
- **`parch`**: Number of parents/children aboard
- **`fare`**: Passenger fare
- **`embarked`**: Port of Embarkation (`0 = C`, `1 = Q`, `2 = S`)
- **`alone`**: Binary indicator showing if passenger traveled alone (`0 = No`, `1 = Yes`)

### Target Variable:
- **`survived`**: Survival status (`0 = Did not survive`, `1 = Survived`)

---

## ⚙️ Preprocessing & ML Pipeline

1. **Feature Cleanup**: Dropped redundant or highly missing columns (`deck`, `embark_town`, `alive`, `class`, `who`, `adult_male`).
2. **Missing Value Imputation**: Filled missing values in `age` with column mean; dropped empty `embarked` rows.
3. **Categorical Encoding**: Converted categorical variables (`sex`, `embarked`) using `LabelEncoder`.
4. **Feature Scaling**: Scaled continuous and numeric features using `StandardScaler` to optimize distance-sensitive models like KNN.
5. **Data Splitting**: 80/20 train-test split (`random_state=42`).

---

## 🤖 Models & Performance Benchmarks

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **80.34%** | 0.79 | 0.80 | 0.79 |
| **K-Nearest Neighbors (KNN, k=5)** | **77.53%** | 0.76 | 0.76 | 0.76 |
| **Gaussian Naive Bayes (GaussianNB)** | *Evaluated* | — | — | — |

---

## 📁 Repository Structure

```
├── Copy_of_TitanicModels.ipynb   # Main Jupyter Notebook containing EDA & ML models
└── README.md                     # Project documentation
```

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/SagarKunnal/Titanic-Survival-Prediction-ML.git
cd Titanic-Survival-Prediction-ML
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Launch Jupyter Notebook
```bash
jupyter notebook Copy_of_TitanicModels.ipynb
```

---

## 📜 Requirements
- Python 3.8+
- `numpy`
- `pandas`
- `seaborn`
- `matplotlib`
- `scikit-learn`
