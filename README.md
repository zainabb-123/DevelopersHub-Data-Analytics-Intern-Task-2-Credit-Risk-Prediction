Loan Prediction — Classification Analysis
Objective
The goal of this project is to predict whether a loan application will be approved or rejected based on applicant attributes. Using a structured dataset of historical loan applications, the notebook builds and evaluates a binary classification model to automate and support lending decisions.
---
Approach
The analysis follows a standard machine learning pipeline across six stages:
1. Data Loading
The dataset is loaded from a zipped CSV file (`loan_prediction.zip`) and read into a pandas DataFrame.
Initial inspection covers data shape, column types, unique categorical values, and a missing-value audit.
2. Handling Missing Data
Categorical columns (`Gender`, `Married`, `Dependents`, `Self_Employed`, `Credit_History`) are imputed using the column mode.
Numerical columns (`LoanAmount`, `Loan_Amount_Term`) are imputed using the column median.
The `Dependents` column is normalised (mapping `"3+"` → `3`) and cast to integer.
The target column `Loan_Status` is label-encoded (`Y` → 1, `N` → 0).
3. Exploratory Visualizations
Three key features are visualised before modelling:
Loan Amount — histogram with KDE to inspect the distribution and skew of requested loan sizes.
Education Level — count plot showing the breakdown of graduate vs. non-graduate applicants.
Applicant Income — histogram with KDE to examine income spread and potential outliers.
4. Data Preprocessing
`Loan_ID` is dropped as a non-predictive identifier.
Remaining categorical features are one-hot encoded via `pd.get_dummies` (with `drop_first=True` to avoid multicollinearity).
The dataset is split 80/20 into training and test sets (`random_state=42`).
5. Model Training
A Logistic Regression model is trained using the `liblinear` solver.
6. Model Evaluation
Predictions are made on the held-out test set.
Performance is assessed via accuracy score and a confusion matrix (visualised as a heatmap).
---
Results & Insights
Logistic Regression serves as a strong, interpretable baseline for this binary classification task, well-suited to the mix of categorical and numerical features after encoding.
Credit history is expected to be among the most influential features, as it is a standard determinant in real-world loan underwriting.
Applicant income and loan amount distributions are right-skewed, suggesting that a log transformation could improve model performance in future iterations.
The confusion matrix breaks down true/false positives and negatives, allowing assessment of both the cost of wrongly denying a valid applicant and the risk of approving an unqualified one — an important trade-off in financial decision-making.
---
Dependencies
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```
Usage
Place `loan_prediction.zip` in `/content/`.
Run all cells in `Untitled24.ipynb` sequentially in a Jupyter or Colab environment.
