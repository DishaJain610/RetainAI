# RetainAI – Customer Churn Prediction & Retention Analysis

RetainAI is a machine learning-based customer churn prediction application that helps businesses identify customers who are likely to leave and understand the factors influencing customer churn.

The project combines data analysis, machine learning, interactive visualisations and AI-powered retention recommendations in a Streamlit dashboard.

## Features

- **Customer Churn Prediction:** Predicts the likelihood of a customer leaving using a trained Random Forest model.
- **Customer Explorer:** Explore customer information and analyse customer behaviour.
- **Customer Segmentation:** Groups customers based on their characteristics.
- **Retention Insights:** Identifies customers with different levels of churn risk.
- **AI Recommendations:** Generates personalised retention strategies using Google Gemini.
- **Interactive Dashboard:** Displays customer metrics and visualisations using Plotly.
- **Data Export:** Allows users to download analysis results.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Plotly
- Google Gemini API
- Joblib

## Dataset

The project uses the Telco Customer Churn dataset, which contains customer information, subscribed services, account details and churn status.

## Project Structure

```text
RetainAI/
│
├── app.py
├── ai_recommendations.py
├── customer_segmentation.py
├── data_preprocessing.py
├── model_training.py
├── model_comparison.py
├── data/
├── saved_model/
├── .streamlit/
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/DishaJain610/RetainAI.git
cd RetainAI
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment:

```bash
.venv\Scripts\activate
```

4. Install the required libraries:

```bash
pip install streamlit pandas numpy scikit-learn plotly joblib google-genai python-dotenv
```

5. Configure your Gemini API key using Streamlit secrets.

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

Never upload this file or share your API key publicly.

6. Run the application:

```bash
streamlit run app.py
```

## Machine Learning

RetainAI uses a Random Forest Classifier to predict customer churn.

The trained model processes customer information and generates churn predictions and probability scores.

## Project Objective

The objective of RetainAI is to demonstrate how machine learning and data analytics can be used to understand customer behaviour, identify potential churn and support data-driven customer retention decisions.

## Author

**Disha Jain**

BCA Student | Aspiring Data Scientist

GitHub: https://github.com/DishaJain610

