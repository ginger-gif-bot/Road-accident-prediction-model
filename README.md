# Road Accident Severity Prediction Model

This repository contains a Machine Learning project developed during a 15-day intensive data science course. The goal of this project is to predict the severity of road accidents based on various environmental, situational, and driver-related factors using a Random Forest classification pipeline.

## 📊 Project Overview

Predicting accident severity can significantly help emergency services, urban planners, and insurance companies allocate resources efficiently and implement proactive safety measures. This project handles a multi-class classification problem to categorize accident severity using behavioral and environmental variables.

### Key Features of the Pipeline:
* **Exploratory Data Analysis (EDA):** Identified and handled missing values across multiple columns.
* **Feature Engineering & Preprocessing:** * Dropped irrelevant identifiers (`Index`) to avoid overfitting.
  * Encoded categorical features (like `Weather_Conditions`, `Light_Conditions`, `Road_Type`, etc.) into numerical values.
  * Split the dataset into training ($80\%$) and testing ($20\%$) sets.
  * Standardized numerical features using `StandardScaler` to optimize model performance.
  * Handled class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique).
* **Model Training:** Implemented a robust `RandomForestClassifier`.
* **Evaluation Metrics:** Evaluated using a comprehensive `classification_report` (Precision, Recall, F1-Score) and a `confusion_matrix`.

---

## 🛠️ Technologies & Libraries Used

The project is built entirely in Python inside a Jupyter Notebook environment, utilizing standard data science and machine learning libraries:

* **Python 3**
* **Pandas:** For data loading, cleaning, and manipulation.
* **NumPy:** For numerical operations.
* **Scikit-Learn (sklearn):** For preprocessing (`StandardScaler`, `LabelEncoder`), dataset splitting, model training (`RandomForestClassifier`), and evaluation.
* **Imbalanced-Learn (imblearn):** Used `SMOTE` to balance the target classes.

---

## 🚀 How to Run the Project Locally

To run this prediction model on your own machine, follow these steps:

### 1. Clone the Repository
Open Git Bash and run:
```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
