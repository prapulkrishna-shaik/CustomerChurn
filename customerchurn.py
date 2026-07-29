# ==============================================================
# CUSTOMER CHURN PREDICTION USING MACHINE LEARNING
# Dataset: Telco Customer Churn
# Author: Your Name
# ==============================================================

# ==========================
# Import Required Libraries
# ==========================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from google.colab import files

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================
# Upload Dataset
# ==========================

print("Upload Telco-Customer-Churn.csv")

uploaded = files.upload()

# ==========================
# Load Dataset
# ==========================

dataset = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\nFirst Five Rows")
display(dataset.head())

# ==========================
# Dataset Information
# ==========================

print("\nDataset Shape")
print(dataset.shape)

print("\nDataset Information")
dataset.info()

print("\nMissing Values")
print(dataset.isnull().sum())

print("\nSummary Statistics")
display(dataset.describe(include='all'))

# ==========================
# Data Cleaning
# ==========================

dataset["TotalCharges"] = pd.to_numeric(
    dataset["TotalCharges"],
    errors="coerce"
)

dataset["TotalCharges"].fillna(
    dataset["TotalCharges"].median(),
    inplace=True
)

# ==========================
# Churn Distribution
# ==========================

plt.figure(figsize=(6,4))

sns.countplot(
    data=dataset,
    x="Churn",
    palette="coolwarm"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")

plt.show()

# ==========================
# Correlation Heatmap
# ==========================

temp = dataset.copy()

label = LabelEncoder()

for col in temp.select_dtypes(include="object").columns:
    temp[col] = label.fit_transform(temp[col])

plt.figure(figsize=(15,10))

sns.heatmap(
    temp.corr(),
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# ==========================
# Encode Categorical Columns
# ==========================

encoder = LabelEncoder()

for column in dataset.select_dtypes(include="object").columns:
    dataset[column] = encoder.fit_transform(dataset[column])

# ==========================
# Split Features & Target
# ==========================

X = dataset.drop(["customerID","Churn"], axis=1)

y = dataset["Churn"]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# Feature Scaling
# ==========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ==========================
# Train Random Forest Model
# ==========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================

y_pred = model.predict(X_test)

# ==========================
# Accuracy
# ==========================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy : {:.2f}%".format(accuracy*100))

# ==========================
# Classification Report
# ==========================

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn","Churn"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()

# ==========================
# Feature Importance
# ==========================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")

display(importance.head(10))

# ==========================
# Plot Feature Importance
# ==========================

plt.figure(figsize=(10,6))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature",
    palette="viridis"
)

plt.title("Top 10 Feature Importance")

plt.xlabel("Importance Score")

plt.ylabel("Feature")

plt.show()

# ==========================
# Sample Predictions
# ==========================

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nSample Predictions")

display(results.head(20))

# ==========================
# Final Message
# ==========================

print("="*60)
print("Customer Churn Prediction Project Executed Successfully!")
print("Algorithm Used : Random Forest Classifier")
print("Accuracy       : {:.2f}%".format(accuracy*100))
print("="*60)