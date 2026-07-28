"""
AI Lab 99 Internship Program - Day 5 Activity
Project Title: Model Evaluation, Explainability, and Error Analysis using Machine Learning
Department: Data Analytics
Script: model_evaluation.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

def main():
    print("=== AI LAB 99 - DAY 5 MODEL EVALUATION ===")
    
    # Define file paths
    data_path = os.path.join("data", "raw", "ecommerce_customer_data.csv")
    report_dir = "reports"
    os.makedirs(report_dir, exist_ok=True)

    # Check if dataset exists
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}. Please place 'ecommerce_customer_data.csv' inside data/raw/")
        return

    # 1. Load Dataset
    df = pd.read_csv(data_path)
    print(f"Dataset loaded successfully. Shape: {df.shape}")

    # 2. Preprocessing & Feature Engineering
    target_col = None
    possible_targets = ["target_category", "Target_Category", "Customer_Segment"]
    for col in possible_targets:
        if col in df.columns:
            target_col = col
            break
            
    if target_col is None:
        target_col = df.columns[-1]

    print(f"Target column identified: '{target_col}'")

    # Features (X) & Target (y)
    drop_cols = [target_col]
    if "customer_id" in df.columns:
        drop_cols.append("customer_id")
    if "Customer_ID" in df.columns:
        drop_cols.append("Customer_ID")

    X = df.drop(columns=drop_cols)
    y = df[target_col]

    # One-hot encoding for categorical variables
    X = pd.get_dummies(X, drop_first=True)

    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Model Training
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("Model training completed.")

    # 5. Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # 6. Metrics Calculation
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')

    # Display Metrics Summary Table
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC'],
        'Value': [f"{acc:.4f}", f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}", f"{roc_auc:.4f}"],
        'Business Interpretation': [
            'Overall correct predictions out of total customers',
            'Out of all positive predictions, how many were actually correct',
            'Out of actual targeted customers, how many were correctly captured',
            'Harmonic balance between Precision and Recall',
            'Model ability to distinguish between different customer classes'
        ]
    })

    print("\n--- PERFORMANCE METRICS SUMMARY ---")
    print(metrics_df.to_string(index=False))

    # 7. Generate & Save Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title('Confusion Matrix - Day 5 Model Evaluation')
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.tight_layout()
    
    cm_path = os.path.join(report_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    print(f"\nConfusion Matrix plot saved successfully at: {cm_path}")

    # 8. Error Analysis & Export Incorrect Records
    incorrect_mask = y_test != y_pred
    errors_df = X_test[incorrect_mask].copy()
    errors_df['Actual'] = y_test[incorrect_mask]
    errors_df['Predicted'] = y_pred[incorrect_mask]
    
    error_csv_path = os.path.join(report_dir, 'incorrect_predictions.csv')
    errors_df.to_csv(error_csv_path, index=True)
    print(f"Error analysis report saved at: {error_csv_path}")

    print("\n=== PROCESS COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()