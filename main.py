"""
Main entry point for Loan Approval Prediction Project.

This file allows running different models
and evaluation steps from a single place.
"""

from src.ann_model import model  # ANN already trains on run
from src.dnn_model import train_dnn
from src.random_forest_model import train_random_forest
from src.xgboost_model import train_xgboost
from src.lightgbm_model import train_lightgbm


def run_all_models():
    """
    Train and evaluate all ML/DL models.
    """

    print("\nRunning Deep Neural Network (DNN)...")
    train_dnn()

    print("\nRunning Random Forest...")
    train_random_forest()

    print("\nRunning XGBoost...")
    train_xgboost()

    print("\nRunning LightGBM...")
    train_lightgbm()


if __name__ == "__main__":
    print("Loan Approval Prediction System")
    print("--------------------------------")

    run_all_models()
