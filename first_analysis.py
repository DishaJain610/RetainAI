import pandas as pd

data = pd.read_csv("data/Telco-Customer-Churn.csv")

print(data.head())
print("\nDataset Shape:", data.shape)
print("\nColumn Names:", data.columns.tolist())