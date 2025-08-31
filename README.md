Handling Missing Numerical Values in Machine Learning

Missing data is a common problem in datasets. If not handled properly, it can lead to biased results or poor model performance.
This document explains different techniques for handling missing numerical values.

1. Remove Missing Values

Description: Drop rows or columns with missing values.

Use Case: When missing data is very small (e.g., <5%).

Example (Python):

import pandas as pd

df = pd.read_csv("data.csv")
df = df.dropna()  # remove rows with NaN values

2. Mean Imputation

Description: Replace missing values with the mean of the column.

Use Case: When data is normally distributed.

Example:

df['age'].fillna(df['age'].mean(), inplace=True)

3. Median Imputation

Description: Replace missing values with the median.

Use Case: When data is skewed (not normally distributed).

Example:

df['salary'].fillna(df['salary'].median(), inplace=True)

4. Mode Imputation (for numerical categories)

Description: Replace with the most frequent value.

Use Case: For categorical-like numerical features (e.g., number of children = 0,1,2).

Example:

df['children'].fillna(df['children'].mode()[0], inplace=True)

5. Forward / Backward Fill

Description: Fill missing values using the previous or next value.

Use Case: For time series data.

Example:

df['temperature'].fillna(method='ffill', inplace=True)  # forward fill
df['temperature'].fillna(method='bfill', inplace=True)  # backward fill

6. Interpolation

Description: Estimate missing values using interpolation.

Use Case: Useful for continuous time-series data.

Example:

df['temperature'] = df['temperature'].interpolate()

7. Using Predictive Models

Description: Train a model to predict missing values.

Use Case: When missing values are not random.

Example:

Use KNN, Linear Regression, or RandomForest to impute missing data.

from sklearn.impute import KNNImputer
import pandas as pd

imputer = KNNImputer(n_neighbors=3)
df_imputed = imputer.fit_transform(df)

8. Using Scikit-learn SimpleImputer

Description: Built-in imputer for mean/median/most frequent strategy.

Example:

from sklearn.impute import SimpleImputer
import numpy as np

imputer = SimpleImputer(strategy='mean')
df[['age']] = imputer.fit_transform(df[['age']])

Best Practices

Always analyze missing values before choosing a method.

Use median if data is skewed.

Use mean if data is normally distributed.

For time-series → prefer forward fill, backward fill, or interpolation.

For ML → use KNN or regression-based imputation.
