
import pandas as pd

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# 1. Dataset dimensions
print("Dataset Shape:", df.shape)

# 2. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 4. Check customer churn
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# 5. Calculate churn percentage
print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# 6. Basic statistical summary
print("\nStatistical Summary:")
print(df.describe())
