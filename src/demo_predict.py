from tensorflow.keras.models import load_model
import numpy as np

# Load the saved model
model = load_model("loan_ann_model.h5")
print("Model loaded successfully!")

# Check input shape (optional)
print("Model input shape:", model.input_shape)

# <<< Interactive input section starts here >>>
ApplicantIncome = int(input("Enter Applicant Income: "))
CoapplicantIncome = int(input("Enter Coapplicant Income: "))
LoanAmount = int(input("Enter Loan Amount: "))
Loan_Amount_Term = int(input("Enter Loan Amount Term: "))
Credit_History = int(input("Enter Credit History (1 or 0): "))
Gender = int(input("Gender (Male=1, Female=0): "))
Married = int(input("Married? (Yes=1, No=0): "))
Education = int(input("Education Graduate=1, Not Graduate=0: "))
Self_Employed = int(input("Self Employed? Yes=1, No=0: "))
Dependents_1 = int(input("Dependents 1? (1 or 0): "))
Dependents_2 = int(input("Dependents 2? (1 or 0): "))
Dependents_3_plus = int(input("Dependents 3+? (1 or 0): "))
Property_Semiurban = int(input("Property Area Semiurban? 1 or 0: "))
Property_Urban = int(input("Property Area Urban? 1 or 0: "))

sample_input = np.array([[ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, 
                          Credit_History, Gender, Married, Education, Self_Employed,
                          Dependents_1, Dependents_2, Dependents_3_plus, 
                          Property_Semiurban, Property_Urban]])

# Predict
pred = model.predict(sample_input)
print("Loan Approval:", "Y" if pred > 0.5 else "N")
