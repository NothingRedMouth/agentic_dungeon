from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "agentic-dungeon-backend"}


def test_game_action(monkeypatch):
    from types import SimpleNamespace

    from src.gm.agent import CompositeToolHandler, GMAgent
    from src.gm.tools import InMemoryToolHandler

    class StubRules:
        def handle(self, name, args):
            return "[SRD passage]"

    class MockOpenAI:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kw):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Вы атакуете врага.", tool_calls=None))]
            )

    mock_agent = GMAgent(
        client=MockOpenAI(),
        model="test",
        handler=CompositeToolHandler(state=InMemoryToolHandler(), rules=StubRules()),
    )
    monkeypatch.setattr("src.main._get_agent", lambda: mock_agent)

    response = client.post("/api/v1/action", json={"prompt": "Атаковать"})
    assert response.status_code == 200
    assert response.json()["narrative"] == "Вы атакуете врага."