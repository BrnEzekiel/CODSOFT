
# Task 1: Titanic Survival Prediction

## Overview
This project predicts whether a passenger aboard the Titanic survived the sinking using historical passenger data. Built as part of the **CodSoft Data Science Virtual Internship** (January 2027).

## Dataset
- **File:** `Titanic-Dataset.csv`
- **Size:** 891 rows × 12 columns
- **Target Variable:** `Survived` (`0` = Did not survive, `1` = Survived)
- **Class Distribution:** 61.6% non-survivors (`0`) vs. 38.4% survivors (`1`)

## Workflow
1. **Exploratory Data Analysis (EDA):** Inspected missing values and visualized survival rates across `Sex` and `Pclass`. Both features showed strong correlation with survival outcomes.
2. **Data Preprocessing:**
   - Dropped non-predictive/sparse columns: `PassengerId`, `Name`, `Ticket`, and `Cabin`.
   - Imputed missing `Age` values with the median and missing `Embarked` values with the mode.
   - One-hot encoded categorical features (`Sex`, `Embarked`) with `drop_first=True`.
   - Split data into 80% training (712 rows) and 20% testing (179 rows) sets with stratification on `Survived`.
3. **Modeling & Evaluation:** Trained and compared **Logistic Regression** and **Random Forest Classifier** models using `scikit-learn`.

## Results

| Model | Accuracy | Survivor (`1`) Precision | Survivor (`1`) Recall | Survivor (`1`) F1-Score | Non-Survivor (`0`) F1-Score |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 80.45% | **0.79** | 0.67 | 0.72 | 0.85 |
| **Random Forest** | **81.56%** | 0.78 | **0.72** | **0.75** | 0.85 |

**Key Takeaway:** The Random Forest model outperformed the Logistic Regression baseline by ~1.1 percentage points in accuracy and improved survivor recall from `0.67` to `0.72` with minimal loss in precision.

## Setup & Usage
```bash
# Create and activate virtual environment
uv venv
.venv\Scripts\activate  # Windows

# Install dependencies
uv pip install pandas numpy matplotlib seaborn scikit-learn ipykernel

```

Open `titanic_prediction.ipynb` in VS Code, select the `.venv` kernel, and run all cells.

## Author

**Brian Onyango Ezekiel**

[Portfolio](https://www.google.com/search?q=https://www.brnezekiel.me) · [GitHub](https://github.com/BrnEzekiel)

