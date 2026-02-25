Step 1: Open Terminal & go to project
cd ~/projects/loan-ann

Step 2: Activate virtual environment
source venv/bin/activate
You should see (venv) at the beginning of the terminal line.

Step 3: Compare Models and Generate Confusion Matrices
python -m src.model_comparison

Step 4: TPredict Loan for New Input
python -m src.predict_test

Step 5 (Optional): Plot training graph
pip install -r requirements.txt
```
loan-approval-ml-models
├─ Accuracy Bar Graph.png
├─ ANN.png
├─ Comparison Matrix.png
├─ data
│  ├─ test.csv
│  └─ train.csv
├─ extras
│  ├─ explore_data.py
│  └─ read_data.py
├─ LightGBM.png
├─ loan approval poster.pdf
├─ loan_ann_model.h5
├─ Logistic R.png
├─ main.py
├─ models
│  └─ loan_ann_model.keras
├─ predictions.csv
├─ Random F.png
├─ README.md
├─ requirements.txt
├─ src
│  ├─ ann_model.py
│  ├─ demo_predict.py
│  ├─ dnn_model.py
│  ├─ evaluate_model.py
│  ├─ explore_data.py
│  ├─ lightgbm_model.py
│  ├─ model_comparison.py
│  ├─ predict_test.py
│  ├─ preprocess_data.py
│  ├─ random_forest_model.py
│  ├─ read_data.py
│  ├─ xgboost_model.py
│  └─ __init__.py
└─ XG B.png

```