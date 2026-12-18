import os
from dotenv import load_dotenv
from google import genai

# Load .env
load_dotenv()

# Get Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

# Create Gemini client
client = genai.Client(api_key=api_key)

# Send a test request
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Say hello and explain in one sentence what an AI agent is."
)

print(response.text)