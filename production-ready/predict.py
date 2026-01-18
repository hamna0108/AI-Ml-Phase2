import joblib
import pandas as pd

# Load the production-ready pipeline
model = joblib.load('churn_pipeline_model.joblib')

# Sample new customer data (raw format)
new_customer = pd.DataFrame([{
    'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'No',
    'tenure': 1, 'PhoneService': 'No', 'MultipleLines': 'No phone service',
    'InternetService': 'DSL', 'OnlineSecurity': 'No', 'Contract': 'Month-to-month',
    'PaymentMethod': 'Electronic check', 'MonthlyCharges': 29.85, 'TotalCharges': 29.85
}])

# Predict directly on raw data
prediction = model.predict(new_customer)
probability = model.predict_proba(new_customer)[:, 1]

print(f"Churn Prediction: {'Yes' if prediction[0] == 1 else 'No'}")
print(f"Churn Probability: {probability[0]:.2%}")