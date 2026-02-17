import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import load_and_preprocess_data
from src.id3_model import train_id3_model, evaluate_model
from src.dl_model import build_dl_model, train_dl_model, plot_history

def main():
    print("Loading and Preprocessing Data...")
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data('data/customer_churn.csv')
    
    if X_train is None:
        print("Failed to load data. Exiting.")
        return

    print(f"Data loaded. Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # --- ID3 Decision Tree ---
    print("\nTraining ID3 Decision Tree...")
    dt_model = train_id3_model(X_train, y_train, max_depth=10) # Limited depth to prevent overfitting
    acc_dt, cm_dt = evaluate_model(dt_model, X_test, y_test, model_name="ID3 Decision Tree")
    
    # --- Deep Learning ---
    print("\nTraining Deep Learning Model...")
    dl_model = build_dl_model(input_dim=X_train.shape[1])
    history = train_dl_model(dl_model, X_train, y_train, X_test, y_test, epochs=20, batch_size=32)
    
    print("\nEvaluating Deep Learning Model...")
    loss, acc_dl = dl_model.evaluate(X_test, y_test, verbose=0)
    print(f"Deep Learning Accuracy: {acc_dl:.4f}")
    
    # Plot history
    if not os.path.exists('reports'):
        os.makedirs('reports')
    plot_history(history, save_path='reports/dl_training_history.png')
    print("Training history plot saved to reports/dl_training_history.png")

    # --- Comparison ---
    print("\n--- Model Comparison ---")
    print(f"ID3 Accuracy: {acc_dt:.4f}")
    print(f"DL Accuracy:  {acc_dl:.4f}")
    
    best_model = "Deep Learning" if acc_dl > acc_dt else "ID3 Decision Tree"
    print(f"\nBest Performing Model: {best_model}")

if __name__ == "__main__":
    main()
