from fastapi import FastAPI
app = FastAPI(
    title="AI Policy Copilot",
    description="An AI-powered policy document assistant",
    version="0.1.0"
)


@app.get("/")
def home():
    return {
        "message": "AI Policy Copilot is running!",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}
