import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt  # <-- added for plots

# Load and preprocess data
train = pd.read_csv("data/train.csv")

# Fill missing values
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    train[col].fillna(train[col].mode()[0], inplace=True)
for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
    train[col].fillna(train[col].median(), inplace=True)

# Encode categorical variables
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

# ===========================
# Build ANN
# ===========================
model = Sequential()
model.add(Dense(16, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ===========================
# Train the model
# ===========================
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=16)

# ===========================
# Plot training history
# ===========================
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy vs Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss vs Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# ===========================
# Evaluate & Save Model
# ===========================
loss, accuracy = model.evaluate(X_val, y_val)
print("Validation Accuracy:", accuracy)

model.save("loan_ann_model.h5")
print("Model saved as loan_ann_model.h5")
