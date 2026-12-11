import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Send a request
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain what image annotation means in simple words."
)

# Display Gemini's response
print(response.text)