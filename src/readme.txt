Step 1: Open Terminal & go to project
cd ~/projects/loan-ann

Step 2: Activate virtual environment
source venv/bin/activate
You should see (venv) at the beginning of the terminal line.

Step 3: See model training & validation accuracy
python src/ann_model.py
This will:
Preprocess the data
Train the ANN model
Show validation accuracy at the end
Save the trained model as loan_ann_model.h5

Step 4: Try a quick prediction demo
python src/demo_predict.py

Step 5 (Optional): Plot training graph
wants to see accuracy vs epochs graph:
python src/ann_model_plot.py