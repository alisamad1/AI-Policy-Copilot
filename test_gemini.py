import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError
project_root = Path(__file__).resolve().parent
load_dotenv(project_root / '.env',override=True)
api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")
if not api_key or not model:
    raise ValueError("Missing Gemini API Key Configuration")
client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    max_retries=0
)
print("Testing Gemini Connection...")
print("Selected Model: ", model)
try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role":"user",
                "content" : "Explain RAG in two simple sentence."
            }
        ],
        temperature=0.2,
        max_tokens=150
    )
    print("\nGemini Connection Successful.")
    print("\nGenerated Responses: ")
    print(response.choices[0].message.content)
except APIStatusError as error:
    print("\nGemini Connection Failed")
    print("HTTP Status", error.status_code)
    print("Error Details:",error.response.text)
except Exception as error:
    print("\nUnexpected Error: ", str(error))