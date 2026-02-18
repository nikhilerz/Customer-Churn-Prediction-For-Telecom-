import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

# Add src to path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import load_and_preprocess_data
from src.id3_model import train_id3_model
from src.dl_model import build_dl_model, train_dl_model

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved {filename}")

def plot_roc_curve(y_true, y_probs, title, filename):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved {filename}")

def plot_model_comparison(accuracies, filename):
    models = list(accuracies.keys())
    acc_values = list(accuracies.values())
    
    plt.figure(figsize=(8, 5))
    bars = plt.bar(models, acc_values, color=['#4c72b0', '#55a868'])
    plt.ylim(0, 1.0)
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Comparison')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}',
                 ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved {filename}")

def main():
    if not os.path.exists('reports'):
        os.makedirs('reports')

    print("Loading and Preprocessing Data...")
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data('data/customer_churn.csv')
    
    if X_train is None:
        print("Failed to load data. Exiting.")
        return

    # --- ID3 Decision Tree ---
    print("\nTraining ID3 Decision Tree...")
    dt_model = train_id3_model(X_train, y_train, max_depth=10)
    y_pred_dt = dt_model.predict(X_test)
    y_prob_dt = dt_model.predict_proba(X_test)[:, 1]
    acc_dt = accuracy_score(y_test, y_pred_dt)
    
    plot_confusion_matrix(y_test, y_pred_dt, 'ID3 Decision Tree Confusion Matrix', 'reports/id3_confusion_matrix.png')
    plot_roc_curve(y_test, y_prob_dt, 'ID3 Decision Tree ROC Curve', 'reports/id3_roc_curve.png')

    # --- Deep Learning ---
    print("\nTraining Deep Learning Model...")
    dl_model = build_dl_model(input_dim=X_train.shape[1])
    train_dl_model(dl_model, X_train, y_train, X_test, y_test, epochs=20, batch_size=32) # Train again to get model state
    
    # Predict
    y_prob_dl = dl_model.predict(X_test).ravel()
    y_pred_dl = (y_prob_dl > 0.5).astype(int)
    _, acc_dl = dl_model.evaluate(X_test, y_test, verbose=0)
    
    plot_confusion_matrix(y_test, y_pred_dl, 'Deep Learning Confusion Matrix', 'reports/dl_confusion_matrix.png')
    plot_roc_curve(y_test, y_prob_dl, 'Deep Learning ROC Curve', 'reports/dl_roc_curve.png')

    # --- Comparison ---
    accuracies = {
        'ID3 Decision Tree': acc_dt,
        'Deep Learning': acc_dl
    }
    plot_model_comparison(accuracies, 'reports/model_comparison.png')
    print("\nAll charts generated in 'reports/' directory.")

if __name__ == "__main__":
    main()
