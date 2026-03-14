# Customer Transaction Prediction

## Project Overview
This project focuses on predicting whether a bank customer will make a transaction in the future. The model is built using supervised machine learning techniques on anonymized numerical customer data.

The goal of the project is to help banks identify customers who are more likely to perform future transactions so that targeted marketing and financial services can be offered.

## Problem Statement
Banks often have large customer datasets but limited insight into which customers are likely to perform transactions. Using machine learning, we aim to build a predictive model that classifies customers into:

1 = Customer will make a transaction  
0 = Customer will not make a transaction

The dataset contains anonymized numerical features representing customer behaviour.

## Dataset Information
The dataset contains:

- ID_code : Unique identifier for each customer
- target : Target variable indicating transaction behaviour
- var_0 to var_199 : Anonymized numerical features

Each row represents one customer.

Total features: 200  
Target variable: Binary classification

## Project Workflow

### 1 Data Understanding
The dataset consists of anonymized customer features. Since feature names are masked, domain interpretation is limited.

The target variable indicates whether a customer will perform a transaction.

### 2 Data Preprocessing
Steps performed:

- Removed ID_code column since it is only an identifier
- Separated features (X) and target variable (y)
- Checked feature distributions
- Handled outliers using RobustScaler

RobustScaler was chosen because it is less sensitive to extreme values.

### 3 Exploratory Data Analysis
Key observations:

- The target variable is highly imbalanced
- Around 10 percent positive class
- Around 90 percent negative class

Feature distributions appear approximately normal.

### 4 Feature Scaling
RobustScaler was applied to reduce the influence of outliers while maintaining the underlying data distribution.

### 5 Dimensionality Reduction
Principal Component Analysis (PCA) was used to reduce dimensionality.

Key result:

- Around 188 principal components retain about 95 percent of the total variance
- This helps reduce computational complexity while preserving important information

### 6 Model Building
Three machine learning models were trained and evaluated:

Logistic Regression  
Random Forest Classifier  
XGBoost Classifier

### 7 Model Evaluation
Since the dataset is imbalanced, evaluation focuses more on ranking performance rather than only accuracy.

Metrics considered include:

- ROC AUC
- Classification performance
- Model comparison

The best model is selected based on its ability to correctly identify customers likely to perform transactions.

## Technologies Used

Python  
NumPy  
Pandas  
Matplotlib  
Seaborn  
Scikit-learn  
XGBoost  

## Project Structure
