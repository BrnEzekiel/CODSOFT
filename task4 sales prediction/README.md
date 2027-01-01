# Task 4: Sales Prediction

This project predicts product sales based on advertising spend across TV, Radio, and Newspaper channels. Built as part of the **CodSoft Data Science Virtual Internship** (January 2027).

## Dataset
- **File:** `advertising.csv`
- **Size:** 200 rows × 4 columns (0 missing values)
- **Target Variable:** `Sales`

## Workflow
1. **Exploratory Data Analysis:** Generated a correlation heatmap and regression scatter plots for `TV`, `Radio`, and `Newspaper` against `Sales`.
2. **Modeling & Evaluation:** Trained and compared **Linear Regression** and **Random Forest Regressor** on an 80/20 train/test split (`random_state=42`).
3. **Visualization:** Plotted Actual vs. Predicted sales comparing both models against the ideal prediction line.

## Results
| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | *<from Cell 3>* | *<from Cell 3>* | *<from Cell 3>* |
| **Random Forest** | *<from Cell 3>* | *<from Cell 3>* | *<from Cell 3>* |

## Author
**Brian Onyango Ezekiel** (`BrnEzekiel`)