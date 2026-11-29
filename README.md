# Telecom Customer Churn Prediction

## Project Overview
This Machine Learning project predicts whether a telecom customer is likely to leave the company (Churn) using customer data.

The goal is to identify customers who are more likely to churn and understand how prediction thresholds affect model performance.

## Dataset
- 7,043 customer records
- Target variable: Churn
- Customer service, tenure, billing and subscription-related features

## Tools & Technologies
- Python
- Pandas
- NumPy
- Scikit-learn

## Project Workflow
- Data loading and exploration
- Data cleaning
- Handling missing values in TotalCharges
- Feature selection
- Encoding categorical variables
- Train-test split (80/20)
- Random Forest Classifier
- Model evaluation
- Threshold analysis

## Model
- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Random state: 42
- Test size: 20%
- Stratified train-test split

## Model Evaluation

| Threshold | Accuracy | Recall | Precision | F1 Score |
|-----------|----------|--------|-----------|----------|
| 0.5 | 79.42% | 47.99% | 65.09% | 55.25% |
| 0.3 | 75.16% | 74.80% | 52.15% | 61.45% |
| 0.2 | 69.34% | 86.06% | 45.79% | 59.78% |

## Key Findings
- Lowering the prediction threshold increases recall.
- Threshold 0.5 provides higher accuracy but misses more churn customers.
- Threshold 0.2 identifies more churn customers but produces more false positives.
- Threshold 0.3 provides a useful balance between recall and precision for this analysis.

## Conclusion
This project demonstrates a practical Machine Learning classification workflow and how threshold selection can affect business decisions in customer churn prediction.

## Author
Computer Science Student | Machine Learning Enthusiast
