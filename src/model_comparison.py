import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from tensorflow.keras.models import load_model

# -----------------------------
# LOAD DATA (CORRECT PATH)
# -----------------------------
data = pd.read_csv("data/train.csv")

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = data[col].fillna(data[col].mode()[0])
    else:
        data[col] = data[col].fillna(data[col].median())

# -----------------------------
# ENCODING CATEGORICAL VARIABLES
# -----------------------------
data = pd.get_dummies(data, drop_first=True)

# Make sure target column name is correct
# Change "Loan_Status" if your column name differs
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# MODELS
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric='logloss'),
    "LightGBM": LGBMClassifier()
}

results = {}
conf_matrices = {}
roc_data = {}

# -----------------------------
# TRAIN & EVALUATE MODELS
# -----------------------------
for name, model in models.items():
    print("\n" + "="*50)
    print(f"Training {name}")
    print("="*50)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print("Accuracy:", round(acc, 4))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    conf_matrices[name] = confusion_matrix(y_test, y_pred)

    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    roc_data[name] = (fpr, tpr, roc_auc)

# -----------------------------
# LOAD ANN MODEL (CORRECT PATH)
# -----------------------------
print("\n" + "="*50)
print("Loading ANN Model")
print("="*50)

ann_model = load_model("loan_ann_model.h5")

y_prob_ann = ann_model.predict(X_test)
y_pred_ann = (y_prob_ann > 0.5).astype(int)

acc_ann = accuracy_score(y_test, y_pred_ann)
results["ANN"] = acc_ann

print("Accuracy:", round(acc_ann, 4))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_ann))

conf_matrices["ANN"] = confusion_matrix(y_test, y_pred_ann)

fpr_ann, tpr_ann, _ = roc_curve(y_test, y_prob_ann)
roc_auc_ann = auc(fpr_ann, tpr_ann)
roc_data["ANN"] = (fpr_ann, tpr_ann, roc_auc_ann)

# -----------------------------
# CONFUSION MATRIX GRID
# -----------------------------
print("\nGenerating Combined Confusion Matrix Grid...")

plt.figure(figsize=(15, 10))

for i, (name, cm) in enumerate(conf_matrices.items()):
    plt.subplot(2, 3, i + 1)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(name)

plt.tight_layout()
plt.savefig("combined_confusion_matrix.png")
plt.close()

# -----------------------------
# ACCURACY BAR GRAPH
# -----------------------------
print("Generating Accuracy Comparison Bar Graph...")

plt.figure()
plt.bar(results.keys(), results.values())
plt.xticks(rotation=45)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.tight_layout()
plt.savefig("accuracy_comparison.png")
plt.close()

# -----------------------------
# ROC CURVE
# -----------------------------
print("Generating ROC Curve Comparison...")

plt.figure()

for name, (fpr, tpr, roc_auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.close()

print("\nALL FILES GENERATED SUCCESSFULLY ✅")
