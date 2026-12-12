#  Clinic No-Show Prediction

##  Project Overview:

This project focuses on predicting whether patients will miss their scheduled medical appointments using Machine Learning techniques.

The project analyzes historical patient appointment data to identify patterns and factors associated with missed appointments. The goal is to help healthcare providers understand appointment attendance behaviour and improve appointment management.

##  Objectives:

- Analyze patient appointment data to identify no-show patterns.
- Perform data cleaning and preprocessing.
- Explore relationships between patient characteristics and appointment attendance.
- Develop machine learning classification models to predict missed appointments.
- Compare model performance using appropriate evaluation metrics.
- Explore the potential business impact of reducing missed appointments.

##  Technologies Used:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

##  Project Workflow:

1. **Data Loading:** Import the healthcare appointment dataset.
2. **Data Preprocessing:** Handle missing values, duplicates, invalid records, and data type conversions.
3. **Exploratory Data Analysis (EDA):** Analyze appointment patterns and identify factors associated with no-shows.
4. **Feature Engineering:** Create meaningful features such as waiting days, previous appointments, and previous no-show rates.
5. **Model Training:** Implement and compare different machine learning classification algorithms.
6. **Hyperparameter Tuning:** Optimize model parameters using RandomizedSearchCV.
7. **Model Evaluation:** Evaluate models using classification metrics and visualizations.
8. **Business Analysis:** Explore the potential impact of identifying patients at risk of missing appointments.

##  Machine Learning Algorithms

The following models were implemented:

- Logistic Regression
- Random Forest Classifier
- HistGradientBoosting Classifier
- Dummy Classifier (Baseline Model)

##  Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Average Precision
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

Additional analysis included probability calibration, business cost analysis, and fairness evaluation.

##  Project Structure

```text
clinic-no-show-analysis/
│
├── clinic-no-show.py
├── README.md
└── name.png
```

## 💡 Expected Outcome

The project aims to identify factors associated with missed medical appointments and develop predictive models that could help healthcare providers make better appointment management decisions.

## 👩‍💻 Author

**Sajna KS**

B.Tech – Artificial Intelligence and Data Science
