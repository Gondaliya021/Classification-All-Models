# Classification-All-Models
A collection of my all hands-on Machine Learning projects. 

# 💎 Diamond Cut Classification App (Streamlit)

An interactive machine learning classification web application built with **Streamlit** and **scikit-learn / XGBoost**. It waits for you to upload a CSV dataset and click **Train & Evaluate Models** before running any training or evaluation, compares multiple classification algorithms, selects the top-performing model by weighted test F1-score, and provides a prediction interface for diamond `cut`.

---

## ✨ Key Features

- **Upload-First Workflow:** Nothing trains or evaluates automatically on page load—first upload a CSV file (`diamonds.csv` format with `cut` target), then click **Train & Evaluate Models**.
- **Preprocessing Pipeline:**
  - Drops `Unnamed: 0` if present and encodes the target (`cut`) via `LabelEncoder`.
  - Uses a stratified **80/20** train-test split (`random_state=42`).
  - Scales numerical columns (`carat`, `depth`, `table`, `price`, `x`, `y`, `z`) with `StandardScaler`.
  - Encodes ordinal categorical columns (`color`, `clarity`) using `OrdinalEncoder` with domain-ordered categories.
- **Multiple Classification Models Compared:**
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier
  - Gradient Boosting Classifier
  - AdaBoost Classifier
  - K-Neighbors Classifier (`KNN`)
  - Gaussian Naive Bayes
  - XGBoost Classifier
- **Evaluation & Best Model Selection:**
  - Computes **Train Accuracy**, **Test Accuracy**, **Train F1 (weighted)**, and **Test F1 (weighted)** to help check overfitting vs. underfitting.
  - Automatically selects the highest Test F1 model, displays a test `classification_report`, and saves model/encoder artifacts via `joblib`.
- **Interactive Prediction:**
  - Enter diamond physical dimensions, price, color, and clarity to predict the `cut` grade (plus class probabilities when supported by the best model).

---

## 📁 Project Structure

```text
diamond-cut-classifier/
├── diamond_clf_app.py      # Single-file Streamlit app (upload, train, evaluate, predict)
├── requirements.txt        # Python dependencies
├── .gitignore              # Ignores virtual envs, cache, and generated .joblib files
└── README.md               # Project documentation
