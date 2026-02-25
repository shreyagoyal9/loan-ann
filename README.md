# 💳 Loan Approval ML Models

A comprehensive Machine Learning project that predicts loan approval using multiple classification algorithms and compares their performance.

This project implements, evaluates, and compares several models including ANN, DNN, Logistic Regression, Random Forest, LightGBM, and XGBoost.

---

# 📌 Project Overview

The goal of this project is to:

- Predict whether a loan application should be approved
- Compare multiple machine learning models
- Evaluate performance using accuracy and confusion matrices
- Generate visual comparison graphs
- Save trained ANN model for future predictions

---

# 🧠 Implemented Models

- Logistic Regression  
- Random Forest  
- Artificial Neural Network (ANN)  
- Deep Neural Network (DNN)  
- LightGBM  
- XGBoost  

---

# 📊 Outputs Generated

- Accuracy comparison bar graph  
- Confusion matrix comparison  
- Individual model performance graphs  
- Trained ANN model (.h5 and .keras format)  
- Predictions saved to `predictions.csv`

---

# ⚙️ Installation & Setup

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/loan-approval-ml-models.git
cd loan-approval-ml-models
```

---

## 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate environment:

### Mac/Linux:
```bash
source venv/bin/activate
```

### Windows:
```bash
venv\Scripts\activate
```

You should see:
```
(venv)
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Running the Project

## 🔍 Compare All Models

This will train and evaluate all models and generate performance graphs.

```bash
python -m src.model_comparison
```

---

## 📈 Evaluate a Model

```bash
python -m src.evaluate_model
```

---

## 🏦 Predict Loan for New Input

```bash
python -m src.predict_test
```

---

## 🎯 Demo Prediction Script

```bash
python -m src.demo_predict
```

---

## ▶ Run Main File (Alternative)

```bash
python main.py
```

---

# 📊 Model Evaluation Metrics

- Accuracy
- Confusion Matrix
- Performance Comparison Graph
- Bar Chart Accuracy Comparison

---

# 🧪 Dataset

The dataset is stored in:

```
data/train.csv
data/test.csv
```

It contains applicant financial and demographic information used for predicting loan approval.

---

# 💾 Saved Models

- `loan_ann_model.h5`
- `models/loan_ann_model.keras`

These can be reused without retraining.

---

# 🛠 Tech Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- LightGBM
- XGBoost
- Matplotlib

---

# 📌 Key Highlights

✔ Multi-model comparison in a single project  
✔ Clean modular structure  
✔ Separate preprocessing pipeline  
✔ Model saving & loading support  
✔ Graphical performance visualization  

---

# 📄 Project Poster

Project summary poster included:

```
loan approval poster.pdf
```

---

# 👨‍💻 Author

Machine Learning Project – Loan Approval Prediction System  

---

# ⭐ Future Improvements

- Hyperparameter tuning with GridSearchCV
- Cross-validation implementation
- Streamlit or Flask deployment
- Feature importance visualization dashboard

---

If you found this project helpful, consider giving it a ⭐ on GitHub!