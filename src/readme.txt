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
