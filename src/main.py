from fastapi import FastAPI

app = FastAPI(title="AgenticDungeon API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "agentic-dungeon-backend"}


@app.post("/api/v1/action")
def game_action(prompt: str = "Осмотреться"):
    return {
        "narrative": f"Вы решили: {prompt}. Система RAG и LLM готова к подключению.",
        "hp": 100,
    }