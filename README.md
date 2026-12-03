# Supervised MAchine Learning Project

We have two types of tasks related to supervised learning that we handled them:
1. A regression model that predicts how much a customer spends per month (MonthlyCharges).
2. A classification model that predicts whether a customer will churn (leave the company) or not

## Table of Contents
- Project Overview
- Preprocessing & Cleaning Steps
- Pipeline Transformer
- Train-Test Split
- Model Building & Training
- Model Evaluation
- Technologies Used
- How to Run

## Project Overview

This project explores telecommunications customer records (WA_Fn-UseC_-Telco-Customer-Churn.csv) to uncover insights into:

Churn & Retention Behavior: Comparing churn rates across contract types (Month-to-month, One year, Two year) and customer tenure.

Churn Prediction Modeling: Training and comparing multiple classifiers (Logistic Regression, SVC, and Random Forest) to identify at-risk customers.


## Preprocessing & Cleaning Steps

Before analysis, the raw dataset was cleaned and prepared into df_clean:

  * The dataset contains 7043 samples distributed across two classes. Customers churn represents approximately 26.53% of the dataset, while Customers don't churn   represents 73.47%.
  * The distribution indicates a imbalanced dataset, with  significant class imbalance.
  * Dropping non-predictive identifier columns (customerID).
  * There are 18 string features, so we converted them to numerical features.
  * Converting TotalCharges from string/object format to numeric (float) and handling missing/blank values
  * Converting [Churn] to binary classes.
  * Droping duplicated rows.
  * Scaling numerical features (tenure, TotalCharges) using StandardScaler.
  * Addressing class imbalance using techniques such as class_weight='balanced'.


## Pipeline Transformer

Creating 2 Pipeline:
* x_linear_transformer:
    - converts str features into numerical featurs and scales numercial columns who has wide range of values
    - using for linear algorthims like: [Logistic Regression - SVM - Linear Regression]
* x_nonlinear_transformer:
    - converts str features into numerical featurs and scales numercial columns who has wide range of values
    - using for linear algorthims like : [Random forest]


## Train-Test Split:

  - Splitting the dataset 80% Training / 20% Testing using stratified sampling (stratify=y) to preserve the churn class ratio.

## Model Building & Training:

- Training and comparing multiple supervised algorithms:
    * Linear Regression 

    * Logistic Regression

    * Random Forest

    * Support Vector Machine (SVM)

## Model Evaluation:

  - Evaluating performance using Accuracy, Precision, Recall, F1-Score,and Confusion Matrices for classification.

  - Evaluating performance using MAE, MSE, and R2 for Regression.

  - Three classification models were trained and evaluated on the test set (1,409 samples: 1,035 No Churn and 374 Churn):

      * Model Comparison — Confusion Matrices (cm_all.png)
      ![Model Comparison — Confusion Matrices](images/cm_all.png) 

      - What it shows: Side-by-side confusion matrices comparing Logistic Regression, SVC, and Random Forest on the test set.
      - Key insight:
        * Logistic Regression achieved the highest churn recall (77.8%, catching 291 out of 374 churners) with an overall accuracy of 74.7% ($F_1 = 0.620$).
        * SVC performed closely behind with 76.7% churn recall (287/374) and 73.2% accuracy ($F_1 = 0.603$).
        
        * Random Forest achieved the highest overall accuracy (75.5%) and lowest false positives (152), but missed more actual churners (48.4% recall, catching 181/374).
      

      * Best Model Confusion Matrix (cm_best_model.png)  
      ![ Best Model Confusion Matrix](images/cm_best_model.png)  
        - What it shows: Detailed confusion matrix for the tuned Logistic Regression model (TN = 761, FP = 274, FN = 82, TP = 292).
        - Key insight: 
          * Selected as the best model for customer retention because it minimizes False Negatives (FN = 82), successfully identifying 78.1% of at-risk customers (292 / 374) before they leave.

## Technologies Used
  - Python 3.x

  - Pandas — Data loading, cleaning, filtering, and grouping

  - NumPy — Numerical operations and array handling

  - Matplotlib — Visualizations and confusion matrix heatmaps

  - Scikit-Learn — Preprocessing, Linear Regression, Logistic Regression, SVC, Random Forest, and model evaluation



## How to Run

Create a virtual environment:
```bash
python -m venv venv
```
Activate the virtual environment on Windows:
```bash
venv\Scripts\Activate
```
Install any listed dependencies:
```bash
pip install -r requirements.txt
```
Running the Assignment
```bash
python supervised_ml_project.ipynb
