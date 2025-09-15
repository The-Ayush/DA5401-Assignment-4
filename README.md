# Credit Card Fraud Detection – Assignment 4

**Student Name:** Ayush Kumar  
**Roll ID:** DA24S019  

---

## 📌 Overview

This repository contains the implementation of **credit card fraud detection** using **logistic regression** combined with advanced **resampling techniques**.  
The goal of the assignment is to handle extreme **class imbalance** in the dataset and evaluate the impact of different rebalancing methods on fraud detection performance.  

The project is divided into three main parts:

1. **Part A – Data Exploration and Baseline Model**  
   - Load and explore the dataset.  
   - Train a baseline **Logistic Regression** model on the imbalanced dataset.  
   - Evaluate performance using **Precision, Recall, F1-score, ROC AUC, and PR AUC**.  

2. **Part B – Resampling Approaches**  
   - **Gaussian Mixture Model (GMM) Oversampling**  
     - Fit a GMM to minority (fraud) samples.  
     - Generate synthetic fraud transactions by sampling from the fitted GMM.  
     - Create balanced datasets for training.  
   - **Clustering-Based Undersampling (CBU)**  
     - Reduce the majority (non-fraud) samples using **ClusterCentroids**.  
     - Explore different undersampling fractions.  
   - **Hybrid CBU + GMM Oversampling**  
     - Apply CBU to shrink majority class.  
     - Apply GMM-based oversampling to grow minority class.  
     - Experiment with different balance ratios and pick the best configuration.  

3. **Part C – Performance Evaluation & Conclusion**  
   - Train and evaluate models on the **original test set**.  
   - Compare **baseline vs. resampled models** using precision, recall, F1, ROC AUC, and PR AUC.  
   - Visualize improvements with **bar charts**.  
   - Provide a **final recommendation** on using GMM for synthetic fraud detection.  

---

## 📂 Files in the Repository

| File Name        | Description |
|------------------|-------------|
| `README.md`      | Project details, usage instructions, and summary (this file). |
| `code.ipynb`     | Jupyter Notebook with complete implementation: data exploration, GMM fitting, resampling, model training, evaluation, and visualization. |
| `creditcard.csv` | Credit card fraud dataset containing anonymized transactions. |

---
pip install pandas numpy matplotlib scikit-learn imbalanced-learn tqdm
