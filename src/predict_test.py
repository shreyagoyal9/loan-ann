# Import libraries
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# 1️⃣ Load the saved ANN model
model = load_model("loan_ann_model.h5")
print("Model loaded successfully!")

# 2️⃣ Load the test dataset
test = pd.read_csv("data/test.csv")
test_ids = test['Loan_ID']  # Keep IDs for reference

# 3️⃣ Preprocess the test dataset
test['Gender'] = test['Gender'].map({'Male':1, 'Female':0})
test['Married'] = test['Married'].map({'Yes':1, 'No':0})
test['Education'] = test['Education'].map({'Graduate':1, 'Not Graduate':0})
test['Self_Employed'] = test['Self_Employed'].map({'Yes':1, 'No':0})

# Fill missing values
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    test[col].fillna(test[col].mode()[0], inplace=True)
for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
    test[col].fillna(test[col].median(), inplace=True)

# One-hot encoding
test = pd.get_dummies(test, columns=['Dependents', 'Property_Area'], drop_first=True)
test.drop('Loan_ID', axis=1, inplace=True)

# Scale numeric features
num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
scaler = StandardScaler()
test[num_cols] = scaler.fit_transform(test[num_cols])  # simple scaling

# 4️⃣ Make predictions
preds = model.predict(test)
preds = (preds > 0.5).astype(int)  # Convert probabilities to 0/1

# 5️⃣ Show predictions
print("Predictions for test dataset:\n", preds)
# 6️⃣ Save predictions to CSV
output = pd.DataFrame({'Loan_ID': test_ids, 'Loan_Status': preds.flatten()})
output['Loan_Status'] = output['Loan_Status'].map({1: 'Y', 0: 'N'})  # convert back to Y/N
output.to_csv("predictions.csv", index=False)
print("Predictions saved to predictions.csv")
