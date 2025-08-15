# 💳 Fraud Detection using Logistic Regression & SMOTE  

Detecting fraudulent transactions using **Machine Learning**, with a complete pipeline for preprocessing, feature engineering, model training, and evaluation. The project leverages **Decisoin Tree** and **SMOTE** to handle class imbalance, achieving high recall for fraud detection.  

---

## 📂 Project Overview  
Fraud detection is a critical task in financial systems. This project uses transaction data to classify whether a transaction is **fraudulent** or **legitimate**.  
The dataset undergoes cleaning, preprocessing, and balancing before training the model.

Dataset_link = https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset?resource=download

---

## 📊 Dataset Summary  

**Data Types & Validity:**  

    Categorical: type, nameOrig, nameDest  
    Numerical: step, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest  
    Target: isFraud  

**Feature Engineering:**  

    balanceDiffOrig = oldbalanceOrg - newbalanceOrig  
    balanceDiffDest = newbalanceDest - oldbalanceDest  
    → These capture inconsistencies in money flow and are strong fraud indicators.  

---

## 🛠 Workflow  

1. **Data Cleaning**  
   - Checked for missing values (none found).  
   - Handled outliers and multicollinearity.  

2. **Preprocessing**  
   - **OneHotEncoder** for categorical features.  
   - **StandardScaler** for numerical features.  
   - Implemented with `ColumnTransformer`.  

3. **Balancing**  
   - Applied **SMOTE (Synthetic Minority Over-sampling Technique)** to handle class imbalance.  

4. **Modeling**  
   - Logistic Regression (binary classification).  
   - Pipeline includes preprocessing + model for end-to-end predictions.  

5. **Evaluation**  
   - Metrics: Accuracy, Precision, Recall, F1-score.  
   - Confusion Matrix to visualize performance.  

---

## 📈 Model Performance  

| Metric       |     Score    |
|--------------|--------------|
| Accuracy     | 0.99%        |
| Precision    | 0.73%        |
| Recall       | 0.97%        |
| F1-Score     | 0.83%        |

*SMOTE significantly improved Recall for fraud detection.*  

---

## 💾 Saving & Loading the Model  

```python
from joblib import dump, load

# Save pipeline
dump(pipeline, "fraud_detection_pipeline.pkl")

# Load pipeline
pipeline_loaded = load("fraud_detection_pipeline.pkl")

# Predict
new_data = [...]  # Provide input data in correct format
predicted_class = pipeline_loaded.predict(new_data)
if predicted_class[0] == 1:
    print("Fraudulent Transaction 🚨")
else:
    print("Legitimate Transaction ✅")
