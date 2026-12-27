
import tomllib
from google import genai

# Read the API key securely
with open(".streamlit/secrets.toml", "rb") as file:
    secrets = tomllib.load(file)

api_key = secrets["GEMINI_API_KEY"]

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Test the connection
try:
    models = client.models.list()
    first_model = next(iter(models), None)

    if first_model:
        print("Gemini connection successful!")
        print("Available model:", first_model.name)
    else:
        print("Connected, but no models were returned.")

except Exception as error:
    print("Gemini connection failed.")
    print("Error:", error)
