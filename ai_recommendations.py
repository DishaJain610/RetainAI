
import tomllib
from pathlib import Path
import streamlit as st
from google import genai


def get_gemini_client():
    """Load the Gemini API key locally or from Streamlit Cloud secrets."""

    api_key = None

    # Streamlit Cloud secrets
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass

    # Local secrets.toml fallback
    if not api_key:
        secrets_path = Path(".streamlit/secrets.toml")

        if not secrets_path.exists():
            raise FileNotFoundError(
                "GEMINI_API_KEY was not found. Check .streamlit/secrets.toml."
            )

        with open(secrets_path, "rb") as file:
            secrets = tomllib.load(file)

        api_key = secrets.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is missing.")

    return genai.Client(api_key=api_key)


def generate_retention_strategy(customer):
    """Generate a personalised retention strategy for one customer."""

    client = get_gemini_client()

    probability = float(customer.get("Churn Probability", 0))

    prompt = f"""
You are an expert customer retention analyst.

Analyse the following customer profile.

CUSTOMER DETAILS
- Contract: {customer.get('Contract', 'Unknown')}
- Tenure: {customer.get('tenure', 'Unknown')} months
- Monthly Charges: ${customer.get('MonthlyCharges', 'Unknown')}
- Total Charges: ${customer.get('TotalCharges', 'Unknown')}
- Internet Service: {customer.get('InternetService', 'Unknown')}
- Online Security: {customer.get('OnlineSecurity', 'Unknown')}
- Tech Support: {customer.get('TechSupport', 'Unknown')}
- Predicted Churn Probability: {probability:.2f}%

Prepare a practical retention report using these headings:

1. Customer Risk Analysis
2. Possible Reasons for Churn
3. Personalised Retention Strategies
4. Suggested Customer Message
5. Recommended Business Action

Instructions:
- Keep the recommendations specific and realistic.
- Suggest actions that a telecom company can actually implement.
- Do not treat possible reasons as confirmed facts.
- Avoid unnecessary technical language.
- Keep the response concise and professional.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text
