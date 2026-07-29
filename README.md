# Customer Churn Prediction using Machine Learning

## Overview

Customer churn is one of the most important business problems in the telecom industry. It occurs when customers stop using a company's services, leading to revenue loss. Predicting customer churn helps businesses identify customers who are likely to leave and take proactive steps to improve customer retention.

This project uses the **IBM Telco Customer Churn Dataset** to build a machine learning model that predicts whether a customer is likely to churn based on their demographic information, account details, and subscribed services.

---

## Objectives

* Perform data cleaning and preprocessing.
* Explore customer behavior using data visualization.
* Train a machine learning model to predict customer churn.
* Evaluate model performance using standard classification metrics.
* Identify the most influential features contributing to customer churn.

---

## Dataset

* **Dataset:** IBM Telco Customer Churn Dataset
* **Total Records:** 7,043
* **Features:** 21
* **Target Variable:** `Churn`

The dataset includes customer information such as:

* Gender
* Senior Citizen Status
* Partner
* Dependents
* Tenure
* Phone Service
* Internet Service
* Contract Type
* Payment Method
* Monthly Charges
* Total Charges
* Churn Status

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## Project Workflow

1. Import the dataset.
2. Handle missing values.
3. Convert categorical features into numerical values.
4. Scale numerical features.
5. Split the dataset into training and testing sets.
6. Train a Random Forest Classifier.
7. Predict customer churn.
8. Evaluate the model using multiple performance metrics.

---

## Machine Learning Algorithm

**Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction accuracy and reduce overfitting.

---

## Model Evaluation

The model was evaluated using:

* Accuracy Score
* Confusion Matrix
* Classification Report
* Feature Importance

**Model Accuracy:** Approximately **78%**

---

## Visualizations

The project includes the following visualizations:

* Customer Churn Distribution
* Correlation Heatmap
* Confusion Matrix
* Top 10 Important Features

---

## Project Structure

```text
Customer-Churn-Prediction/
│
├── customer_churn_prediction.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── README.md
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/customer-churn-prediction.git
```

Move into the project directory:

```bash
cd customer-churn-prediction
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python customer_churn_prediction.py
```

---

## Future Improvements

* Compare multiple machine learning algorithms.
* Perform hyperparameter tuning.
* Improve model performance using feature engineering.
* Handle class imbalance.
* Deploy the model using Streamlit or Flask.
* Build an interactive Power BI dashboard.

---

## Learning Outcomes

Through this project, I learned:

* Data preprocessing techniques.
* Exploratory Data Analysis (EDA).
* Feature encoding and scaling.
* Machine learning model development.
* Model evaluation using classification metrics.
* Business interpretation of customer churn predictions.

---

## Author

**Shaik Prapul**

* LinkedIn: https://www.linkedin.com/in/shaik-prapul-krishna/
* GitHub: https://github.com/prapulkrishna-shaik

---

## License

This project is intended for educational and portfolio purposes.
