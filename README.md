# Predicting Student Employability with Machine Learning (R)

Course project for **Data Analytics** (Prof. Mario Rosario Guarracino), University of Cassino and Southern Lazio, 2026.
Shared with the professor's permission. The course dataset is not included.

## Goal

Using data on 4,500 students (18 predictors), the project answers two questions:

- **Regression:** predict a student's **mock interview score**, evaluated with RMSE.
- **Classification:** predict whether a student is **placed in a job** (`placement_status`), evaluated with accuracy.

Each target is removed from the data when predicting the other, so neither model "cheats".

## Data cleaning

| Issue found | Decision |
|---|---|
| Gender coded 4 ways (Male / M / Female / F) | Recoded to Male / Female |
| CGPA stored as text, one value "###" | Converted to numbers; "###" set to missing |
| One impossible age (230000) | Set to missing |
| Missing values in CGPA, age, 10th %, 12th %, communication score | Filled with the training-sample median |
| 209 targets equal to the mean (filled values) | Removed from the regression data only |
| 24 target outliers outside the IQR fences | Capped at the fences |

The same cleaning rules are applied to the test file, using medians from the training sample only.

## Method

- Random 90% training sample (4,050 rows) with `set.seed(79769)`, split 80% train / 20% validation.
- Four models compared: linear regression and a random forest for the score, logistic regression and a random forest for placement (random forests with 300 trees).

## Results

| Task | Model | Validation result |
|---|---|---|
| Regression | **Linear regression** | **RMSE 7.981** |
| Regression | Random forest | RMSE 8.398 |
| Classification | **Logistic regression** | **Accuracy 0.742** |
| Classification | Random forest | Accuracy 0.742 |

Final models: **linear regression** (lowest RMSE) and **logistic regression** (same accuracy as the random forest, but simpler to interpret), refitted on the full 90% sample to predict the 500 test students.

## Key findings

- Mock interview performance is driven mainly by **technical, communication and aptitude scores**, with CGPA next.
- Simple linear models perform as well as random forests here, which suggests the relationships are mostly linear.
- About 1 in 4 validation students is misclassified: test scores explain only part of job placement, and other factors are not in the data.

## Files

- `79769_script.R`: full analysis (cleaning, exploratory analysis, models, plots, predictions)
- `79769_presentation.pdf`: six-slide summary of the method and results

## How to run

1. Install R and the `randomForest` package: `install.packages("randomForest")`
2. Place `train_students.csv` and `test_students.csv` (course data, not included) in the working folder.
3. Run `79769_script.R`. It saves the plots and `79769_prediction.csv`.

## Author

Abigiya Tariku Hailegebriel · [LinkedIn](https://www.linkedin.com/in/Abigiya-Tariku-Hailegebriel) · [Gender gap project](https://github.com/Abigiya240/education-work-gender-gap-analysis)
