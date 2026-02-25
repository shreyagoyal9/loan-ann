"""
Model Evaluation using Confusion Matrix and Metrics.

This script evaluates the trained ANN model only
using confusion matrix, precision, recall, and F1-score.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


 
# 1️⃣ Load dataset
 
data = pd.read_csv("data/train.csv")

 
# 2️⃣ Preprocess data (same as training)
 
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    data[col] = data[col].fillna(data[col].mode()[0])


for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
    data[col] = data[col].fillna(data[col].median())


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

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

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

 
# 3️⃣ Load trained ANN model
 
model = load_model("loan_ann_model.h5")
print("ANN model loaded successfully!")

 
# 4️⃣ Predictions
 
y_pred_prob = model.predict(X_val)
y_pred = (y_pred_prob > 0.5).astype(int)

 
# 5️⃣ Metrics
 
acc = accuracy_score(y_val, y_pred)
print(f"\nAccuracy: {acc:.2f}\n")

print("Classification Report:")
print(classification_report(y_val, y_pred))

 
# 6️⃣ Confusion Matrix
 
cm = confusion_matrix(y_val, y_pred)
print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Rejected", "Approved"],
    yticklabels=["Rejected", "Approved"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - ANN Model")
plt.tight_layout()
plt.show()
