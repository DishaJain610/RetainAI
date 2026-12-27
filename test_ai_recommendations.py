
from ai_recommendations import generate_retention_strategy

customer = {
    "Contract": "Month-to-month",
    "tenure": 3,
    "MonthlyCharges": 95.50,
    "TotalCharges": 286.50,
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "Churn Probability": 85.5
}

result = generate_retention_strategy(customer)

print("\n===== RETAINAI AI RECOMMENDATIONS =====\n")
print(result)
