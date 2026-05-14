# 💳 Credit Card Fraud Detection — Machine Learning

> **A machine learning project tackling one of fintech's most critical challenges — detecting fraudulent credit card transactions in a highly imbalanced dataset using Logistic Regression and Decision Tree classifiers, with proper evaluation metrics focused on Recall over Accuracy.**

---

## 📌 Project Overview

Credit card fraud costs the global economy billions of dollars every year. The challenge isn't just building a model — it's building one that works on **severely imbalanced data** where fraud makes up less than 0.2% of all transactions. This project demonstrates the complete fraud detection pipeline, with particular focus on choosing the right evaluation metrics for imbalanced classification problems.

**Analyst:** Jawad Khan — Aspiring Data Analyst  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Jawad%20Khan-blue?logo=linkedin)](https://www.linkedin.com/in/jawad-khan-133755408)
[![GitHub](https://img.shields.io/badge/GitHub-jawad--khan710-black?logo=github)](https://github.com/jawad-khan710)

---

## 🎯 Problem Statement

Given a dataset of European cardholder transactions — most features anonymized via PCA for confidentiality — can a model reliably flag fraudulent transactions while minimizing missed fraud (false negatives)? In fraud detection, **missing a fraud is far more costly than a false alarm**, which makes Recall the most critical metric.

---

## 📂 Project Structure

```
credit-card-fraud-detection/
│
├── credit_card_fraud_detection-By-Jawad-Khan.ipynb  # Full ML pipeline notebook
├── creditcard.csv                                    # Transaction dataset
├── requirements.txt                                  # Python dependencies
└── README.md                                         # Project documentation
```

> ⚠️ **Dataset Note:** The dataset is large. Download it from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the root folder.

---

## 🗃️ Dataset

Real credit card transactions made by **European cardholders** in September 2013.

| Feature | Description |
|---------|-------------|
| `Time` | Seconds elapsed since the first transaction |
| `V1–V28` | PCA-transformed features (anonymized for confidentiality) |
| `Amount` | Transaction amount in Euros |
| `Class` | **Target** — 0 = Legitimate, 1 = Fraudulent |

**Class imbalance:** Fraudulent transactions represent only ~0.17% of all records — making this a highly imbalanced classification problem.

---

## 🔧 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.0-lightblue?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-1.26-orange?logo=numpy)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.4-red?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Ready-green)
![imbalanced--learn](https://img.shields.io/badge/imbalanced--learn-SMOTE%20Ready-purple)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8-blueviolet)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-teal)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

---

## 🔄 Project Workflow

```
Raw Transaction Data (creditcard.csv)
      ↓
1. Data Exploration
   • Shape, dtypes, info
   • Removed duplicate transactions
   • Confirmed zero missing values (heatmap)
   • Plotted all feature distributions (histograms)
      ↓
2. Class Imbalance Analysis
   • Visualized target distribution
   • Confirmed severe imbalance (~0.17% fraud)
      ↓
3. Feature Scaling
   • StandardScaler on 'Amount' → 'scaled_amount'
   • StandardScaler on 'Time' → 'scaled_time'
   • Dropped original Amount and Time columns
      ↓
4. Train-Test Split
   • 80/20 split with stratify=y
     (preserves class ratio in both sets)
      ↓
5. Model Training & Evaluation
   ┌─────────────────────────┐
   │ Logistic Regression     │ → Strong precision baseline
   │ Decision Tree (depth=5) │ → Improved Recall (key for fraud)
   └─────────────────────────┘
      ↓
6. Evaluation Metrics
   • Accuracy, Precision, Recall
   • Classification Report
   • Confusion Matrix
```

---

## ⚖️ Why Recall Matters More Than Accuracy Here

In fraud detection, the cost of different errors is **not equal**:

| Error Type | Meaning | Cost |
|------------|---------|------|
| False Negative | Fraud missed — flagged as legitimate | 💥 **Very High** — customer loses money |
| False Positive | Legitimate flagged as fraud | Low — minor inconvenience |

A model that predicts "Legitimate" for every transaction would have **99.83% accuracy** but catch **zero fraud**. That's why this project prioritizes **Recall** — catching as many real frauds as possible.

---

## 🤖 Models & Results

| Model | Key Strength |
|-------|-------------|
| **Logistic Regression** | High precision — low false alarm rate |
| **Decision Tree (max_depth=5)** | Improved Recall — catches more real fraud |

> Decision Tree was preferred for this use case because **higher Recall** is the business priority in fraud detection.

---

## 💡 Key Insights

- The dataset is **severely imbalanced** — standard accuracy is misleading; Precision, Recall, and F1 are the right metrics.
- PCA-transformed features (V1–V28) show expected centered distributions, with some extreme skewness in a few features — potential fraud signals.
- **Stratified train-test split** ensures the rare fraud class is represented in both training and test sets.
- Decision Tree improved Recall over Logistic Regression — catching more fraudulent transactions at the cost of slightly more false alarms.

---

## 🚀 Future Improvements

- [ ] Apply **SMOTE** (Synthetic Minority Oversampling) using `imbalanced-learn` to better handle class imbalance
- [ ] Train **XGBoost** — handles imbalance natively and typically outperforms DT on tabular data
- [ ] Use **ROC-AUC and PR-AUC curves** for more robust imbalanced evaluation
- [ ] Add **cost-sensitive learning** (assign higher misclassification cost to fraud class)
- [ ] Deploy as a **real-time transaction scoring API** with Flask

---

## ⚙️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/jawad-khan710/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset from Kaggle
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place creditcard.csv in the root folder

# 4. Launch the notebook
jupyter notebook credit_card_fraud_detection-By-Jawad-Khan.ipynb
```

---

## 📬 Connect with Me

> *This project is part of my Data Analytics & Machine Learning learning journey.*  
> *Open to feedback, collaboration, and opportunities!*

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/jawad-khan-133755408)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/jawad-khan710)
