# Credit Risk Modelling and Prediction System

## Project Overview

This project focuses on developing a machine learning-based Credit Risk Prediction System that evaluates loan applicants based on their demographic, financial and loan-related attributes.

Using the German Credit dataset, multiple classification algorithms are implemented and evaluated to predict whether an applicant represents Good or Bad credit risk.

The best-performing model is integrated into an interactive Streamlit application, allowing users to enter applicant details and obtain credit risk predictions.

## Objectives

- Understand patterns and relationships in credit applicant data.
- Perform data cleaning and exploratory data analysis.
- Develop and compare multiple machine learning classification models.
- Optimize model hyperparameters using GridSearchCV.
- Build an interactive application for credit risk prediction.

## Dataset

**Dataset:** German Credit Dataset

Original dataset contains:
- 1,000 records
- 11 columns

### Features Used

| Feature | Description |
|---|---|
| Age | Applicant's age |
| Sex | Applicant's gender category |
| Job | Job classification |
| Housing | Housing status |
| Saving accounts | Savings category |
| Checking account | Checking account category |
| Credit amount | Requested credit amount |
| Duration | Credit duration in months |

**Target Variable:** Risk (Good / Bad)

After removing records containing missing values, 522 records remained for modelling.

## Project Workflow

### 1. Data Cleaning and Preprocessing
- Inspected dataset structure and data types.
- Analysed missing values.
- Removed records containing missing values.
- Checked duplicate records.
- Removed unnecessary columns.
- Encoded categorical variables using LabelEncoder.

### 2. Exploratory Data Analysis
Performed exploratory analysis using:
- Histograms and boxplots.
- Categorical distribution analysis.
- Correlation heatmaps.
- Group-based statistical analysis.
- Credit amount and loan duration comparisons across risk categories.

### 3. Model Development

Implemented and compared four classification algorithms:

1. Decision Tree Classifier
2. Random Forest Classifier
3. Extra Trees Classifier
4. XGBoost Classifier

### 4. Hyperparameter Optimization

Used GridSearchCV with:
- 5-fold cross-validation.
- Accuracy as the optimization metric.
- Multiple hyperparameter combinations.
- Stratified 80:20 train-test split.

### 5. Model Evaluation

| Algorithm | Test Accuracy |
|---|---:|
| Decision Tree | 60.00% |
| Random Forest | 66.67% |
| Extra Trees | 62.86% |
| XGBoost | **71.43%** |

XGBoost achieved the highest test accuracy among the four evaluated models and was selected for the Streamlit application.

### 6. Streamlit Application

Developed an interactive web application that allows users to:
- Enter applicant age.
- Select gender and job category.
- Select housing and account categories.
- Enter credit amount.
- Specify loan duration.
- Generate a Good/Bad credit risk prediction.

The trained XGBoost model and categorical encoders are loaded using Joblib.

## Technology Stack

- **Programming:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Optimization:** GridSearchCV
- **Application Development:** Streamlit
- **Model Persistence:** Joblib

## Project Structure

```text
Credit-Risk-Modelling/
│
├── Credit_fraud_Code.ipynb
├── app.py
├── Xgb_credit_model.pkl
├── Sex_encoder.pkl
├── Housing_encoder.pkl
├── Saving accounts_encoder.pkl
├── Checking account_encoder.pkl
│
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Credit-Risk-Modelling
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit joblib
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## Limitations

- Missing-value removal substantially reduced the available dataset.
- Further preprocessing improvements and leakage-safe validation are required.
- Model evaluation can be strengthened using precision, recall, F1-score and ROC-AUC.
- Predictions should not be used for actual lending decisions without further validation and fairness assessment.

## Conclusion

This project demonstrates the practical implementation of a complete machine learning workflow, from data exploration and preprocessing to model comparison, hyperparameter optimization and interactive application development.

The project provided hands-on experience in applying ensemble learning techniques, particularly XGBoost, to a financial classification problem.
