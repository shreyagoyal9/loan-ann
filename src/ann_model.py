import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input

MODEL_PATH = "models/loan_ann_model.keras"

def train_ann():
    # Load model if exists
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        return evaluate_model(model)
    
     
    # Load and preprocess data
     
    train = pd.read_csv("data/train.csv")

    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
        train[col] = train[col].fillna(train[col].mode()[0])
    for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
        train[col] = train[col].fillna(train[col].median())

    train['Gender'] = train['Gender'].map({'Male':1, 'Female':0})
    train['Married'] = train['Married'].map({'Yes':1, 'No':0})
    train['Education'] = train['Education'].map({'Graduate':1, 'Not Graduate':0})
    train['Self_Employed'] = train['Self_Employed'].map({'Yes':1, 'No':0})
    train['Loan_Status'] = train['Loan_Status'].map({'Y':1, 'N':0})

    train = pd.get_dummies(train, columns=['Dependents', 'Property_Area'], drop_first=True)
    train.drop('Loan_ID', axis=1, inplace=True)

    X = train.drop('Loan_Status', axis=1)
    y = train['Loan_Status']

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols] = scaler.transform(X_val[num_cols])

     
    # Build ANN
     
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(16, activation='relu'),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=16, verbose=0)

    # Save model
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    
    return evaluate_model(model, X_val, y_val)

def evaluate_model(model, X_val=None, y_val=None):
    # If validation data not passed, read it
    if X_val is None or y_val is None:
        data = pd.read_csv("data/train.csv")
        for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
            data[col] = data[col].fillna(data[col].mode()[0])
        for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
            data[col] = data[col].fillna(data[col].median())
        data['Gender'] = data['Gender'].map({'Male':1, 'Female':0})
        data['Married'] = data['Married'].map({'Yes':1, 'No':0})
        data['Education'] = data['Education'].map({'Graduate':1, 'Not Graduate':0})
        data['Self_Employed'] = data['Self_Employed'].map({'Yes':1, 'No':0})
        data['Loan_Status'] = data['Loan_Status'].map({'Y':1, 'N':0})
        data = pd.get_dummies(data, columns=['Dependents', 'Property_Area'], drop_first=True)
        data.drop('Loan_ID', axis=1, inplace=True)
        X = data.drop('Loan_Status', axis=1)
        y = data['Loan_Status']
        _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    return accuracy

 
# Run if executed directly
 
if __name__ == "__main__":
    acc = train_ann()
    print(f"ANN Validation Accuracy: {acc:.4f}")
