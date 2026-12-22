# Credit Score Prediction System

## Project Overview
The Credit Score Prediction System is a machine learning application that predicts a customer's credit score category based on their financial information and payment behaviour.

The system classifies customers into three categories:
- Good
- Standard
- Poor

## Objectives
- Explore and analyse customer financial data.
- Identify patterns and relationships among financial features.
- Build and evaluate multiple machine learning classification models.
- Develop an interactive application for credit score prediction.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models
The following classification algorithms were evaluated:

| Model | Accuracy |
|---|---:|
| Random Forest | 82.08% |
| Extra Trees | 80.93% |
| Decision Tree | 76.80% |
| Logistic Regression | 75.85% |
| Gradient Boosting | 73.02% |

Random Forest achieved the highest accuracy and was selected as the final model.

## Project Structure
```text
Credit_Score_Prediction/
├── app.py
├── credit_score_model.pkl
├── preprocessor.pkl
├── requirements.txt
└── README.md
```

## Installation and Execution

1. Clone or download this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Start the Streamlit application:

```bash
streamlit run app.py
```

4. Enter customer financial details and click **Predict Credit Score**.

## Results
The Random Forest model achieved an accuracy of 82.08% on the test dataset.

The Streamlit interface allows users to enter customer details and receive a predicted credit score category.

## Conclusion
This project demonstrates how machine learning can analyse financial information and identify patterns associated with credit score categories. It combines exploratory data analysis, model evaluation and an interactive prediction interface.
