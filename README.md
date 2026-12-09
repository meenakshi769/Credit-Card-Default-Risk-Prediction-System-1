# Credit Card Default Risk Prediction System

## 1. Project Overview

The Credit Card Default Risk Prediction System is a Machine Learning project that predicts whether a credit card customer is likely to default on their payment.

The project uses customer financial information, payment history, and billing details to estimate the probability of credit card default.

## 2. Problem Statement

Credit card default is a major concern for financial institutions. Identifying customers who may fail to make their payments helps institutions assess credit risk and make better lending decisions.

This project develops a Machine Learning model to predict credit card default risk using historical customer data.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Git and GitHub

## 4. Machine Learning Approach

The project follows these steps:

1. Data collection and exploration
2. Data preprocessing
3. Feature engineering
4. Feature selection
5. Model training and evaluation
6. Hyperparameter tuning
7. Pipeline creation
8. Prediction using Streamlit

### Final Model

Random Forest Classifier

### Model Performance

- Test Accuracy: 81.63%
- Cross-Validation F1 Score: 0.4767
- Precision (Default Class): 0.65
- Recall (Default Class): 0.37
- F1 Score (Default Class): 0.47

### Best Hyperparameters

- n_estimators: 100
- max_depth: None
- min_samples_split: 2
- min_samples_leaf: 2

## 5. Project Structure

```text
Credit_Card_Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── Clean_Credit_Card_Default_Dataset.csv
│
├── experiments/
│   └── experiment_log.csv
│
├── models/
│   ├── final_credit_default_model.pkl
│   └── credit_default_pipeline.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── logs/
├── requirements.txt
└── README.md
```

## 6. Application Features

- Customer financial information input
- Credit card default risk prediction
- Default probability display
- Dark Mode toggle
- Model performance dashboard
- Dataset overview
- Prediction history
- Prediction logging
- Experiment tracking
- Error logging

## 7. How to Run the Project Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/meenakshi769/Credit-Card-Default-Risk-Prediction-System-1.git
```

### Step 2: Open the Project Folder

```bash
cd Credit-Card-Default-Risk-Prediction-System-1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

## 8. Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:**

https://credit-card-default-risk-prediction-system-1-u7lwbadzx9h268kr6.streamlit.app

## 9. Version Control

Git and GitHub are used for project version control and source code management.

## 10. Conclusion

This project demonstrates an end-to-end Machine Learning workflow, from data preprocessing and model development to pipeline creation, interactive application development, experiment tracking, and cloud deployment.

The system provides an interactive interface for estimating credit card default risk using a trained Random Forest model.