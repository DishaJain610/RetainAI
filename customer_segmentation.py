
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Select customer behaviour features
features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

X = df[features]

# Preprocessing and clustering pipeline
pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ))
])

# Train clustering model
df["Cluster"] = pipeline.fit_predict(X)

# Display cluster distribution
print("\nCUSTOMER SEGMENT DISTRIBUTION")
print(df["Cluster"].value_counts().sort_index())

# Create cluster profiles
profile = df.groupby("Cluster").agg(
    Customers=("customerID", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean"),
    Average_Total_Charges=("TotalCharges", "mean"),
    Churn_Rate=("Churn", lambda x: (x == "Yes").mean() * 100)
)

print("\nCUSTOMER SEGMENT PROFILES")
print(profile.round(2))

# Visualize clusters
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="tenure",
    y="MonthlyCharges",
    hue="Cluster",
    palette="viridis",
    s=60
)

plt.title("RetainAI - Customer Segmentation")
plt.xlabel("Customer Tenure (Months)")
plt.ylabel("Monthly Charges")
plt.tight_layout()

plt.savefig("customer_segments.png")
plt.show()

# Save segmented customer data
df.to_csv("customer_segments.csv", index=False)

print("\nCustomer segmentation completed!")
print("Saved: customer_segments.csv")
print("Saved: customer_segments.png")
