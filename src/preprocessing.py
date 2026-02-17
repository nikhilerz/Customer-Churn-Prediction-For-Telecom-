import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_data(filepath):
    """
    Loads the Telco Customer Churn dataset and applies preprocessing.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None, None, None, None

    # Drop customerID as it's not a feature
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    # Convert TotalCharges to numeric, coercing errors (empty strings become NaN)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Fill NaN values in TotalCharges with 0 (or median)
    df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # Encode target variable 'Churn'
    le = LabelEncoder()
    df['Churn'] = le.fit_transform(df['Churn'])

    # Identify categorical and numerical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns
    
    # Remove Churn from numerical_cols if present (it's target)
    numerical_cols = [col for col in numerical_cols if col != 'Churn']

    # One-Hot Encoding for categorical variables
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # Split features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling Numerical Features
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    return X_train, X_test, y_train, y_test, scaler

if __name__ == "__main__":
    # Test the preprocessing
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data(r'data/customer_churn.csv')
    if X_train is not None:
        print("Data loaded and preprocessed successfully.")
        print(f"Training Data Shape: {X_train.shape}")
        print(f"Testing Data Shape: {X_test.shape}")
    else:
        print("Data loading failed.")
