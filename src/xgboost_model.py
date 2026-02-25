"""
XGBoost model for Loan Approval Prediction

Industry-grade gradient boosting algorithm
used for tabular classification problems.
"""

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def train_xgboost():
    """
    Trains an XGBoost classifier and
    returns accuracy on validation data.
    """

     
    # 1️⃣ Load dataset
     
    data = pd.read_csv("data/train.csv")

     
    # 2️⃣ Handle missing values
     
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
        data[col].fillna(data[col].mode()[0], inplace=True)

    for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
        data[col].fillna(data[col].median(), inplace=True)

     
    # 3️⃣ Encode categorical data
     
    data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})
    data['Married'] = data['Married'].map({'Yes': 1, 'No': 0})
    data['Education'] = data['Education'].map({'Graduate': 1, 'Not Graduate': 0})
    data['Self_Employed'] = data['Self_Employed'].map({'Yes': 1, 'No': 0})
    data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

    data = pd.get_dummies(
        data,
        columns=['Dependents', 'Property_Area'],
        drop_first=True
    )

    data.drop('Loan_ID', axis=1, inplace=True)

     
    # 4️⃣ Split features & target
     
    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

     
    # 5️⃣ Scale numeric features
     
    num_cols = [
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History'
    ]

    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols] = scaler.transform(X_val[num_cols])

     
    # 6️⃣ Train XGBoost model
     
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        eval_metric='logloss',
        random_state=42
    )

    model.fit(X_train, y_train)

     
    # 7️⃣ Evaluate model
     
    y_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)

    print(f"XGBoost Accuracy: {accuracy:.2f}")

    return accuracy
