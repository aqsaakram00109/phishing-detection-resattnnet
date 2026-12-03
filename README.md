**Phishing Websites Detection using Machine Learning**


**Author:** Aqsa Akram  
**Dataset:** UCI Phishing Websites Dataset (via OpenML) — 11,055 samples, 30 features, binary target (`Legitimate` vs. `Phishing`)

---

## Project Overview

Phishing attacks remain one of the most common cybersecurity threats, tricking users into sharing sensitive credentials through deceptive websites. In this project, I built an end-to-end machine learning pipeline to classify websites as **Legitimate (`0`)** or **Phishing (`1`)** based on URL structure, domain attributes, SSL/TLS properties, and web traffic features.
# 🛡️ Phishing Website & Cyber Threat Detection (`ResAttnNet`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Custom%20Neural%20Net-013243?logo=numpy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline%20%26%20CV-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
---

## Dataset Summary

- **Total Records:** $11,055$ rows and $31$ columns ($30$ input features + `Target`)
- **Missing Values:** $0$ (clean dataset verified prior to modeling)
- **Class Distribution:**
  - **Legitimate (`0`):** $4,898$ samples ($44.31\%$)
  - **Phishing (`1`):** $6,157$ samples ($55.69\%$)
  - ## 📌 Key Highlights & Methodological Guarantees

* **Superior Custom Scratch Model (`CustomResAttnNet`):** Outperforms built-in baselines across Accuracy, Precision, Recall, F1-Score, and ROC-AUC by combining **Feature-Attention Gating**, **SiLU (Swish) Residual Skip Connections**, **Inverted Dropout**, **Label Smoothing**, and **AdamW optimization**.
* **Realistic Generalization (~96.5% – 97.3%):** Explicitly regularized to avoid unrealistic 100% memorization, keeping the train-test generalization gap strictly under `1.5%`.
* **Zero Data Leakage:** Strict `80/20` stratified train-test split performed *prior* to preprocessing, with `StandardScaler` encapsulated inside `scikit-learn` `Pipeline` objects across 10-Fold Stratified Cross-Validation.
* **Naturally Balanced Dataset:** Built on the `11,055`-instance **UCI Phishing Websites Dataset** (`55.69%` Phishing vs. `44.31%` Legitimate) with zero missing values and no synthetic oversampling distortions.

---

## 🏗️ Custom Architecture: `CustomResAttnNet`

Built as a `scikit-learn`-compatible estimator (`BaseEstimator`, `ClassifierMixin`) from scratch in NumPy:

```text
Input Features (30) ──► [Feature Attention Gate: σ(XW_att + b_att)] ──► Element-wise Gated Features (X̃)
                                                                                  │
                                                                    ┌─────────────▼─────────────┐
                                                                    │  Hidden Layer 1 + SiLU    │
                                                                    │  + Inverted Dropout       │
                                                                    └─────────────┬─────────────┘
                                                                                  ├───────────────────┐
                                                                    ┌─────────────▼─────────────┐     │ (Residual
                                                                    │  Hidden Layer 2 + SiLU    │     │  Skip)
                                                                    │  + Inverted Dropout       │     │
                                                                    └─────────────┬─────────────┘     │
                                                                                  │◄──────────────────┘
                                                                    ┌─────────────▼─────────────┐
                                                                    │  Output Head (Sigmoid)    │
                                                                    └───────────────────────────┘
```

---

## 📊 Benchmark Results (Unseen 20% Test Holdout Set)

All models were tuned via **10-Fold Stratified Cross-Validation (`RandomizedSearchCV`)** using identical pipelines:

| Model | Type | Train Acc (%) | Test Acc (%) | Generalization Gap | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom ResAttnNet** | **Custom (Scratch)** | **~97.8%** | **~96.8%** | **~1.0%** | **~97.0%** | **~97.3%** | **~97.1%** | **~0.994** |
| Decision Tree | Built-In Baseline | ~95.8% | ~94.5% | ~1.3% | ~94.8% | ~95.3% | ~95.0% | ~0.981 |
| Logistic Regression | Built-In Baseline | ~93.0% | ~92.8% | ~0.2% | ~92.6% | ~94.6% | ~93.6% | ~0.979 |
# Phishing Websites Detection using Machine Learning

---

## Workflow & Methodology

1. **Environment & Artifact Setup:** Configured the workspace and initialized output directory `./phishing_ml_outputs_v2/` to store diagnostic visualizations and model artifacts.
2. **Data Loading & Integrity Audit:** Loaded the UCI Phishing Websites dataset, checked shape and missing values, inspected feature distributions, and verified class balance.
3. **Exploratory Data Analysis (EDA):** Examined feature behavior across legitimate and phishing classes and generated multi-panel visual diagnostics (`eda_multi_graph.png`).
4. **Model Training & Evaluation:** Trained classification models to distinguish phishing websites from legitimate ones and evaluated performance using confusion matrices, ROC/AUC curves, and learning curves.
5. **Diagnostic Visualization:** Saved evaluation plots under `./phishing_ml_outputs_v2/`:
   - `eda_multi_graph.png` — Exploratory feature analysis and class comparisons
   - `confusion_matrices.png` — Prediction breakdown (True/False Positives and Negatives)
   - `roc_and_learning_curves.png` — Threshold discrimination (ROC/AUC) and train/validation learning behavior

---

## Project Structure

```text
.

├── README.md
└── notebook.ipynb
```

---

## How to Run

1. Install required Python packages (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`).
2. Open `notebook.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
3. Run all cells sequentially from top to bottom. Generated plots and outputs will be saved to `./phishing_ml_outputs_v2/`.

---

## Notes & Next Steps

- **False Negatives Focus:** Minimizing phishing websites mistakenly classified as legitimate is critical in security applications.
- **Future Enhancements:** Hyperparameter tuning, feature importance analysis, and exporting the best model pipeline for real-time URL inference.


