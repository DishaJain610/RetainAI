# ✦ RetainAI – Customer Churn Prediction & Retention Analysis

RetainAI is a machine learning-based customer analytics project that predicts customer churn and helps businesses understand customer behaviour. It uses data analysis, machine learning and AI-generated recommendations to support better customer retention decisions.

## 🚀 Live Demo

[Open RetainAI Dashboard](https://retainai-wjhqnbkzfzcfdfyzxxyvgg.streamlit.app/)

## 📌 Project Overview

Customer churn occurs when customers stop using a company's products or services. RetainAI analyses customer data to identify potential churn, explore customer segments and generate retention strategies.

The project combines machine learning and interactive visualizations to turn customer data into useful business insights.

## ✨ Features

- **Customer Analytics:** Explore customer data and important business metrics.
- **Churn Prediction:** Predict whether a customer is likely to leave.
- **Customer Segmentation:** Group customers based on their characteristics and behaviour.
- **Retention Insights:** Understand churn patterns and identify areas for improvement.
- **AI-Powered Recommendations:** Generate customer retention strategies using Google Gemini.
- **Interactive Dashboard:** Explore insights through charts, visualizations and filters.

## 📊 Dashboard Screenshots

### 1. Overview
![RetainAI Overview]!![alt text](overview.png)

### 2. Customer Segmentation
![Customer Segmentation]![alt text](<Churn Prediction.png>)

### 3. Churn Prediction
![Churn Prediction]!![alt text](<Churn Prediction-1.png>)

### 4. Retention Insights
![Retention Insights](<Retention Insights.png>)

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas & NumPy | Data manipulation |
| Scikit-learn | Machine learning |
| Random Forest | Churn prediction |
| Plotly | Interactive visualizations |
| Streamlit | Dashboard development |
| Joblib | Model saving and loading |
| Google Gemini API | AI-generated recommendations |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
RetainAI/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── saved_model/
│   ├── churn_model.pkl
│   └── features.pkl
│
├── screenshots/
│   ├── overview.png
│   ├── customer_segmentation.png
│   ├── churn_prediction.png
│   └── retention_insights.png
│
├── app.py
├── ai_recommendations.py
├── customer_segmentation.py
├── data_preprocessing.py
├── model_training.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Additional files may be present in the repository.*

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/DishaJain610/RetainAI.git
cd RetainAI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

For Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Gemini API

Create a `.streamlit/secrets.toml` file and add:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

Keep your API key private. Never upload this file to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

## 🤖 Machine Learning Model

RetainAI uses a Random Forest Classifier to predict customer churn based on customer information and service-related features.

The trained model is saved using Joblib and integrated into the Streamlit application for predictions.

## 🎯 Project Objectives

- Understand customer churn using data analysis.
- Apply machine learning to predict customer behaviour.
- Identify meaningful customer segments.
- Explore factors that influence customer retention.
- Use AI-generated recommendations to support business decisions.

## 👩‍💻 Developed By

**Disha Jain**

BCA Student | Data Science & Machine Learning Enthusiast

- GitHub: [DishaJain610](https://github.com/DishaJain610)
- Project Repository: [RetainAI](https://github.com/DishaJain610/RetainAI)
- Live Application: [RetainAI Dashboard](https://retainai-wjhqnbkzfzcfdfyzxxyvgg.streamlit.app/)

---

*RetainAI is an academic portfolio project developed to explore data science, machine learning and customer analytics.*