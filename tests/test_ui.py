"""UI tests: drive the Streamlit page with a canned api_client."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from scenario_miner.ui import api_client

APP = str(Path(__file__).parents[1] / "src/scenario_miner/ui/app.py")
JPEG = b"\xff\xd8\xff\xd9"


def _hit(token: str, score=None) -> dict:
    return {
        "frame_token": token, "scene_name": "scene-0001", "scene_description": "d",
        "channel": "CAM_FRONT", "timestamp": 1, "score": score,
        "image_url": f"/frames/{token}/image", "object_counts": {"car": 2}, "tags": ["cyclist"],
    }


COVERAGE = {
    "total_samples": 4,
    "tags": [{"tag": "cyclist", "samples": 2, "share": 0.5}],
    "by_scene": {"scene-0001": {"cyclist": 2}},
    "cooccurrence": {"cyclist": {"cyclist": 2}},
    "can": {"with": 3, "without": 1},
    "redundancy": {"pairs": 10, "quantiles": {"p50": 0.5, "p90": 0.8, "p99": 0.9}, "above_0_95": 1},
}


def _patch(monkeypatch):
    tag_rows = [{"tag": "cyclist", "samples": 2, "share": 0.5}]
    monkeypatch.setattr(api_client, "tags", lambda: tag_rows)
    monkeypatch.setattr(api_client, "scenarios", lambda t, c, n: [_hit("a"), _hit("b")])
    monkeypatch.setattr(api_client, "search", lambda q, c, t, n: [_hit("s", 0.31)])
    monkeypatch.setattr(api_client, "image_bytes", lambda hit: None)
    monkeypatch.setattr(api_client, "coverage", lambda: COVERAGE)


def test_search_hint_without_input(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("Type a description" in i.value for i in at.info)


def test_browse_by_tag_renders_every_hit(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP).run()
    at.multiselect[0].select("cyclist").run()
    assert not at.exception
    assert len(at.markdown) >= 2 and sum("scene-0001" in m.value for m in at.markdown) == 2


def test_text_search_shows_score(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP).run()
    at.text_input[0].set_value("bus").run()
    assert not at.exception
    assert any("score 0.310" in c.value for c in at.caption)


def test_coverage_page_renders(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP).run()
    at.sidebar.radio[0].set_value("Coverage").run()
    assert not at.exception
    assert any("3 samples with CAN" in m.value for m in at.main.markdown)


def test_api_error_is_shown_not_raised(monkeypatch):
    _patch(monkeypatch)

    def boom():
        raise api_client.ApiError("Cannot reach the API")

    monkeypatch.setattr(api_client, "tags", boom)
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("Cannot reach" in e.value for e in at.error)
