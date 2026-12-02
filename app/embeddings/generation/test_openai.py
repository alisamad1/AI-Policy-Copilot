import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
project_root = Path(__file__).resolve().parents[3]
env_path = project_root / ".env"
load_dotenv(env_path, override=True)
api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )
client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
def test_connection():
    print("Connecting to Google Gemini...")
    print("Selected Model:", model)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. "
                    "Respond clearly and concisely."
                )
            },
            {
                "role": "user",
                "content": (
                    "Reply with exactly: "
                    "Gemini API connection successful."
                )
            }
        ]
    )
    print("\n========== GEMINI API TEST ==========")
    print(response.choices[0].message.content)
    print("\nGemini connection test completed!")
if __name__ == "__main__":
    test_connection()