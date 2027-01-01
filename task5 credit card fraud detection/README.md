
# Task 5: Credit Card Fraud Detection

This project builds machine learning models to identify fraudulent credit card transactions from a heavily imbalanced dataset. Built as part of the **CodSoft Data Science Virtual Internship** (January 2027).

## Dataset

- **File:** `creditcard.csv` *(excluded from Git via `.gitignore` due to GitHub's 100 MB file size limit)*
- **Size:** 284,807 transactions × 31 columns (0 missing values)
- **Target Variable:** `Class` (`0` = Legitimate, `1` = Fraud)
- **Class Imbalance:** 284,315 legitimate vs. 492 fraud (**0.1727%** fraud)

## Workflow

1. **Exploratory Data Analysis:** Inspected class imbalance (log-scale count plot) and compared transaction amounts across classes (fraud mean: `122.21` vs. legitimate mean: `88.29`).
2. **Leakage-Free Preprocessing:** Performed a stratified 80/20 train/test split (`random_state=42`) *before* fitting `StandardScaler` on `Amount` and `Time` to prevent data leakage.
3. **Handling Class Imbalance:** Compared 1:1 random undersampling against `class_weight="balanced"` on the full training set.
4. **Evaluation & Threshold Tuning:** Evaluated models using **PR-AUC** (`average_precision_score`) alongside **ROC-AUC**, then tuned the classification threshold to maximize F1-score for the fraud class.

## Results (Fraud Class — Test Set: 56,962 transactions, 98 fraud)

| Model                   | Setup                               |     ROC-AUC     |      PR-AUC      |   Precision   |     Recall     |    F1-Score    |
| :---------------------- | :---------------------------------- | :--------------: | :--------------: | :------------: | :------------: | :------------: |
| Logistic Regression     | Balanced (default `0.50`)         |      0.9722      |        —        |      0.06      |      0.92      |      0.11      |
| Random Forest           | 1:1 Undersampled (`0.50`)         |      0.9733      |        —        |      0.04      |      0.91      |      0.08      |
| Logistic Regression     | Balanced (tuned `~1.00`)          |      0.9722      |      0.7159      |      0.83      |      0.82      |      0.82      |
| **Random Forest** | **Balanced (tuned `0.39`)** | **0.9573** | **0.8629** | **0.88** | **0.84** | **0.86** |

## Key Takeaways

- **Random Forest (balanced + tuned)** achieved the best overall performance with **0.8629 PR-AUC** and **0.86 F1-score**, catching **82 of 98** fraud cases while falsely flagging only **11 of 56,864** legitimate transactions.
- **PR-AUC** provided a much clearer picture than ROC-AUC on this heavily imbalanced dataset.

## Author

**Brian Onyango Ezekiel** (`BrnEzekiel`)
