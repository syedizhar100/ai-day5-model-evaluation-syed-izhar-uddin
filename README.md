# 🤖 Day 5: AI Model Evaluation & Error Analysis

Welcome to **Day 5** of the AI & Data Analytics Internship series. This project focuses on evaluating classical machine learning models, analyzing performance metrics across multiple classes, visualizing feature importances, and performing detailed error analysis using exported evaluation logs.

---

## 📌 Project Overview

The objective of this module is to rigorously evaluate trained classification models on unseen test data. Beyond simple accuracy scores, this project dives deep into class-wise performance, confusion matrices, and misclassification patterns to ensure robust and unbiased model predictions.

---

## 🎯 Key Objectives

* **Model Performance Evaluation**: Compute precision, recall, F1-score, and accuracy across target classes.
* **Confusion Matrix Visualization**: Generate and export high-resolution confusion matrix heatmaps.
* **Feature Importance Analysis**: Identify the key features driving the model's predictions.
* **Error Logging**: Isolate misclassified instances and export them to `reports/incorrect_predictions.csv` for qualitative review.

---

## 📁 Repository Structure

```text
ai-day5-model-evaluation-syed-izhar-uddin/
│
├── data/                         # Raw and processed datasets
├── notebooks/
│   └── Day5_Model_Evaluation.ipynb # Complete evaluation pipeline & visuals
├── reports/
│   ├── confusion_matrix.png      # Generated confusion matrix heatmap
│   ├── feature_importance.png    # Feature importance bar chart
│   └── incorrect_predictions.csv # Exported misclassified test instances
├── model_evaluation.py           # Python script for reproducible evaluation
├── README.md                     # Project documentation
└── requirements.txt              # Environment dependencies