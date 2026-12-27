
import kagglehub
import shutil
from pathlib import Path

# Download dataset from Kaggle
path = kagglehub.dataset_download(
    "blastchar/telco-customer-churn"
)

print("Dataset downloaded to:", path)

# Find the CSV file
download_folder = Path(path)
csv_files = list(download_folder.rglob("*.csv"))

if not csv_files:
    print("No CSV file found!")
else:
    # Create data folder in RetainAI
    data_folder = Path("data")
    data_folder.mkdir(exist_ok=True)

    # Copy and rename dataset
    destination = data_folder / "Telco-Customer-Churn.csv"
    shutil.copy2(csv_files[0], destination)

    print("Dataset successfully saved!")
    print("Location:", destination.resolve())
