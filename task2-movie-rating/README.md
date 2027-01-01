
# Task 2: Movie Rating Prediction

This project predicts IMDb movie ratings using historical film metadata (year, duration, votes, genre, director, and lead actors). Built as part of the **CodSoft Data Science Virtual Internship** (January 2027).

## Dataset

- **File:** `IMDb Movies India.csv`
- **Cleaned Size:** 7,919 rows × 10 columns (after dropping rows with missing target ratings)
- **Target Variable:** `Rating` (continuous score from 1.1 to 10.0)

## Workflow

1. **Data Cleaning:** Removed rows missing `Rating`, extracted numeric values from `Year`, `Duration`, and `Votes`, filled remaining numeric nulls with medians, and filled missing categorical fields with `"Unknown"`.
2. **Feature Engineering:** Applied `log1p` transformation to skewed `Votes` and performed **target encoding** on `Genre`, `Director`, `Actor 1`, `Actor 2`, and `Actor 3` using only the training set to prevent data leakage.
3. **Modeling & Evaluation:** Trained and compared **Linear Regression** and **Random Forest Regressor** on an 80/20 train/test split.

## Results

| Model                       |              MAE |             RMSE |              R² |
| --------------------------- | ---------------: | ---------------: | ---------------: |
| **Linear Regression** | **0.8960** | **1.1556** | **0.2817** |
| Random Forest               |           0.9084 |           1.1920 |           0.2358 |

## Author

**Brian Onyango Ezekiel** (`BrnEzekiel`)
