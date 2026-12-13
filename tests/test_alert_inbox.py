from fastapi.testclient import TestClient

from scenario_miner.alert_inbox import MAX_ALERTS, create_app


def test_alert_inbox_stores_and_lists(capsys):
    client = TestClient(create_app())
    assert client.get("/alerts").json() == []
    for i in range(MAX_ALERTS + 5):
        response = client.post("/alert", json={"text": f"alert {i}", "drop": "d1"})
        assert response.status_code == 200
    alerts = client.get("/alerts").json()
    # the last 20, oldest first, with the posted fields kept
    assert MAX_ALERTS == 20
    assert [a["text"] for a in alerts] == [f"alert {i}" for i in range(5, 25)]
    assert all(a["drop"] == "d1" and a["received_at"] for a in alerts)
    out = capsys.readouterr().out
    assert "ALERT: alert 0\n" in out and "ALERT: alert 24\n" in out


def test_alert_without_text_is_stored_as_json(capsys):
    client = TestClient(create_app())
    assert client.post("/alert", json={"error": "boom"}).status_code == 200
    (alert,) = client.get("/alerts").json()
    assert alert["text"] == '{"error": "boom"}'
    assert 'ALERT: {"error": "boom"}' in capsys.readouterr().out


def test_alert_body_must_be_a_json_object():
    client = TestClient(create_app())
    assert client.post("/alert", json=["not", "an", "object"]).status_code == 422
    assert client.get("/alerts").json() == []


def test_each_app_has_its_own_inbox():
    first, second = TestClient(create_app()), TestClient(create_app())
    first.post("/alert", json={"text": "only in the first"})
    assert second.get("/alerts").json() == []
