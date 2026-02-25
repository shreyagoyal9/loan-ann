import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

 
# Load dataset to recreate preprocessing structure
 
data = pd.read_csv("data/train.csv")

for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    data[col] = data[col].fillna(data[col].mode()[0])

for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
    data[col] = data[col].fillna(data[col].median())

data['Gender'] = data['Gender'].map({'Male': 1, 'Female': 0})
data['Married'] = data['Married'].map({'Yes': 1, 'No': 0})
data['Education'] = data['Education'].map({'Graduate': 1, 'Not Graduate': 0})
data['Self_Employed'] = data['Self_Employed'].map({'Yes': 1, 'No': 0})
data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

data = pd.get_dummies(data, columns=['Dependents', 'Property_Area'], drop_first=True)
data.drop('Loan_ID', axis=1, inplace=True)

X = data.drop('Loan_Status', axis=1)

# Save column order
feature_columns = X.columns

# Scale numeric columns
num_cols = [
    'ApplicantIncome',
    'CoapplicantIncome',
    'LoanAmount',
    'Loan_Amount_Term',
    'Credit_History'
]

scaler = StandardScaler()
scaler.fit(X[num_cols])

 
# Load trained ANN model
 
model = load_model("loan_ann_model.h5")
print("\nModel loaded successfully!")

 
# Take User Input
 
print("\nEnter Applicant Details:\n")

user_data = {
    'Gender': 1 if input("Gender (Male/Female): ").strip().lower() == 'male' else 0,
    'Married': 1 if input("Married (Yes/No): ").strip().lower() == 'yes' else 0,
    'Education': 1 if input("Education (Graduate/Not Graduate): ").strip().lower() == 'graduate' else 0,
    'Self_Employed': 1 if input("Self Employed (Yes/No): ").strip().lower() == 'yes' else 0,
    'ApplicantIncome': float(input("Applicant Income: ")),
    'CoapplicantIncome': float(input("Coapplicant Income: ")),
    'LoanAmount': float(input("Loan Amount: ")),
    'Loan_Amount_Term': float(input("Loan Term: ")),
    'Credit_History': float(input("Credit History (1/0): "))
}

# Dependents
dependents = input("Dependents (0/1/2/3+): ").strip()
for col in feature_columns:
    if "Dependents_" in col:
        user_data[col] = 1 if col.split("_")[1] == dependents else 0

# Property Area
property_area = input("Property Area (Urban/Semiurban/Rural): ").strip()
for col in feature_columns:
    if "Property_Area_" in col:
        user_data[col] = 1 if col.split("_")[2].lower() == property_area.lower() else 0

# Convert to DataFrame
input_df = pd.DataFrame([user_data])

# Ensure column alignment
for col in feature_columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[feature_columns]

# Scale numeric columns
input_df[num_cols] = scaler.transform(input_df[num_cols])

 
# Prediction
 
prediction_prob = model.predict(input_df)
prediction = (prediction_prob > 0.5).astype(int)

if prediction[0][0] == 1:
    print("\n✅ Loan Approved")
else:
    print("\n❌ Loan Not Approved")