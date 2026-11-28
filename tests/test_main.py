from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "agentic-dungeon-backend"}


def test_game_action():
    response = client.post("/api/v1/action?prompt=Атаковать")
    assert response.status_code == 200
    assert "narrative" in response.json()