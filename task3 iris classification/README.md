# Task 3: Iris Flower Classification

This project classifies Iris flowers into three species (`Iris-setosa`, `Iris-versicolor`, and `Iris-virginica`) based on sepal and petal measurements. Built as part of the **CodSoft Data Science Virtual Internship** (January 2027).

## Dataset
- **File:** `IRIS.csv`
- **Size:** 150 rows × 5 columns (0 missing values)
- **Target Variable:** `species` (perfectly balanced: 50 samples per class)

## Workflow
1. **Exploratory Data Analysis:** Inspected summary statistics and plotted a Seaborn pairplot across all four features.
2. **Preprocessing & Splitting:** Stratified 80/20 train/test split (`random_state=42`) with `StandardScaler` pipelines for Logistic Regression and KNN.
3. **Modeling & Evaluation:** Trained and compared **Logistic Regression**, **K-Nearest Neighbors (k=5)**, and **Random Forest** using accuracy, classification report, and a confusion matrix.

## Results
| Model | Accuracy |
|---|---:|
| **Logistic Regression** | **93.33%** |
| **KNN (k=5)** | **93.33%** |
| Random Forest | 90.00% |

## Author
**Brian Onyango Ezekiel** (`BrnEzekiel`)