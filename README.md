# Elevate Labs AI/ML Internship - Task 1

## Objective
The objective of this task is to clean and preprocess the Titanic dataset to prepare it for Machine Learning.

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset
Titanic Dataset

## Steps Performed
- Imported the dataset using Pandas.
- Explored the dataset using `head()`, `info()`, `describe()`, and `isnull()`.
- Handled missing values:
  - Filled `Age` with the median.
  - Filled `Embarked` with the mode.
  - Dropped the `Cabin` column.
- Encoded categorical columns (`Sex` and `Embarked`) using Label Encoding.
- Standardized the `Age` and `Fare` columns using `StandardScaler`.
- Visualized outliers using boxplots.
- Removed outliers using the IQR method.
- Saved the cleaned dataset as `Titanic_Cleaned.csv`.

## Output Files
- Titanic-Dataset.csv
- Titanic_Cleaned.csv
- task2.py
- README.md