from __future__ import annotations


def test_api_session_flow(api):
    client, _, _ = api

    assert client.get("/health").json()["status"] == "ok"

    created = client.post("/api/v1/sessions", json={"prompt_profile": "storyteller"})
    assert created.status_code == 201
    session_id = created.json()["session_id"]

    action = client.post(f"/api/v1/sessions/{session_id}/actions", json={"prompt": "I open the door."})
    assert action.status_code == 200
    body = action.json()
    assert body["session_id"] == session_id
    assert body["narrative"] == "The goblin raises a knife."
    assert [call["name"] for call in body["tool_calls"]] == ["spawn_entity"]
    assert body["metadata"]["narrative_words"] > 0

    view = client.get(f"/api/v1/sessions/{session_id}").json()
    assert [m["role"] for m in view["history"]] == ["user", "assistant"]
    assert view["entities"]["e1"]["name"] == "goblin"
    assert view["events"][0]["name"] == "spawn_entity"

    assert "Style:" in client.get("/api/v1/prompts/storyteller").json()["system_prompt"]
    assert {p["name"] for p in client.get("/api/v1/prompts").json()} >= {"default", "strict_rules"}
    assert {p["name"] for p in client.get("/api/v1/plugins").json()} >= {
        "tool_call_log",
        "narrative_stats",
        "prompt_suffix",
    }
    toggled = client.post("/api/v1/plugins/narrative_stats/toggle?enabled=false")
    assert toggled.json() == {"name": "narrative_stats", "enabled": False}


def test_api_errors(api):
    client, _, factory = api

    assert client.post("/api/v1/sessions", json={"prompt_profile": "nope"}).status_code == 400
    missing = client.post("/api/v1/sessions/missing/actions", json={"prompt": "hi"})
    assert missing.status_code == 404
    assert client.get("/api/v1/sessions/missing").status_code == 404
    assert client.get("/api/v1/prompts/nope").status_code == 404
    assert client.post("/api/v1/plugins/nope/toggle").status_code == 404

    session_id = client.post("/api/v1/sessions", json={}).json()["session_id"]
    factory.error = "upstream down"
    failed = client.post(f"/api/v1/sessions/{session_id}/actions", json={"prompt": "hi"})
    assert failed.status_code == 502
    assert "upstream down" in failed.json()["detail"]


def test_delete_session(api):
    client, _, _ = api
    session_id = client.post("/api/v1/sessions", json={}).json()["session_id"]

    assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 204
    assert client.get(f"/api/v1/sessions/{session_id}").status_code == 404
