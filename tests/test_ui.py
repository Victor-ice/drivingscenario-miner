"""UI tests: drive the Streamlit page with a canned api_client."""

import io
from pathlib import Path

import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from scenario_miner.ui import api_client

APP = str(Path(__file__).parents[1] / "src/scenario_miner/ui/app.py")


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
    return buf.getvalue()


def _images(node) -> list:
    """All `image` elements, walking into columns."""
    found = [node] if getattr(node, "type", None) == "image" else []
    for child in getattr(node, "children", {}).values():
        found += _images(child)
    return found


def _hit(token: str, score=None) -> dict:
    return {
        "frame_token": token,
        "scene_name": "scene-0001",
        "scene_description": "d",
        "channel": "CAM_FRONT",
        "timestamp": 1,
        "score": score,
        "image_url": f"/frames/{token}/image",
        "object_counts": {"car": 2},
        "tags": ["cyclist"],
    }


COVERAGE = {
    "total_samples": 4,
    "tags": [
        {"tag": "cyclist", "samples": 2, "share": 0.5},
        {"tag": "rain", "samples": 0, "share": 0.0},
    ],
    "by_scene": {"scene-0001": {"cyclist": 2, "rain": 0}},
    "cooccurrence": {"cyclist": {"cyclist": 2, "rain": 0}, "rain": {"cyclist": 0, "rain": 0}},
    "can": {"with": 3, "without": 1},
    "snapshot": {
        "version": 2,
        "drop_name": "drop2",
        "near_duplicates": 410,
        "near_dup_cutoff": 0.99,
    },
    "redundancy": {
        "pairs": 10,
        "quantiles": {"p50": 0.5, "p90": 0.8, "p99": 0.9},
        "above_0_95": 1,
        "histogram": {
            "below": 7,
            "bins": [{"from": round(0.8 + i * 0.01, 2), "pairs": 3 * (i == 19)} for i in range(20)],
        },
    },
}


def _patch(monkeypatch):
    tag_rows = [{"tag": "cyclist", "samples": 2, "share": 0.5}]
    monkeypatch.setattr(api_client, "tags", lambda: tag_rows)
    monkeypatch.setattr(api_client, "scenarios", lambda t, c, n, hide=False: [_hit("a"), _hit("b")])
    monkeypatch.setattr(api_client, "search", lambda q, c, t, n, hide=False: [_hit("s", 0.31)])
    monkeypatch.setattr(api_client, "image_bytes", lambda hit: _png())
    st.cache_data.clear()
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
    assert len(_images(at.main)) == 2  # one image per canned hit


def test_missing_image_shows_caption(monkeypatch):
    _patch(monkeypatch)
    monkeypatch.setattr(api_client, "image_bytes", lambda hit: None)
    at = AppTest.from_file(APP).run()
    at.multiselect[0].select("cyclist").run()
    assert not at.exception
    assert not _images(at.main)
    assert sum("(image unavailable)" in c.value for c in at.caption) == 2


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
    assert any("Tags with no hits: rain." in m.value for m in at.main.markdown)
    assert any("7 pairs below 0.80" in c.value for c in at.caption)
    # the marking cut-off comes from the snapshot; 0.95 is only the histogram's reference line
    texts = [m.value for m in at.main.markdown]
    assert any("410 frames marked" in t and "cut-off 0.99" in t for t in texts)
    assert not any("provisional" in t for t in texts)


def test_failed_image_is_fetched_again_on_next_run(monkeypatch):
    _patch(monkeypatch)
    monkeypatch.setattr(api_client, "image_bytes", lambda hit: None)
    at = AppTest.from_file(APP).run()
    at.multiselect[0].select("cyclist").run()
    assert not _images(at.main)
    monkeypatch.setattr(api_client, "image_bytes", lambda hit: _png())  # the API is back
    at.run()
    assert not at.exception
    assert len(_images(at.main)) == 2  # a failure is not cached


def test_api_error_is_shown_not_raised(monkeypatch):
    _patch(monkeypatch)

    def boom():
        raise api_client.ApiError("Cannot reach the API")

    monkeypatch.setattr(api_client, "tags", boom)
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("Cannot reach" in e.value for e in at.error)


def test_ui_checkbox_sends_flag(monkeypatch):
    _patch(monkeypatch)
    seen = []

    def fake_search(q, c, t, n, hide=False):
        seen.append(hide)
        return [_hit("s", 0.31)]

    monkeypatch.setattr(api_client, "search", fake_search)
    at = AppTest.from_file(APP).run()
    box = at.checkbox[0]
    assert box.label == "Hide near-duplicates (latest snapshot)"
    assert box.value is False  # default off
    at.text_input[0].set_value("bus").run()
    assert seen[-1] is False
    at.checkbox[0].check().run()
    assert not at.exception
    assert seen[-1] is True


def test_ui_checkbox_sends_flag_for_tag_browse(monkeypatch):
    _patch(monkeypatch)
    seen = []

    def fake(t, c, n, hide=False):
        seen.append(hide)
        return [_hit("a")]

    monkeypatch.setattr(api_client, "scenarios", fake)
    at = AppTest.from_file(APP).run()
    at.checkbox[0].check()
    at.multiselect[0].select("cyclist").run()
    assert seen[-1] is True


def test_coverage_shows_latest_snapshot(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(APP).run()
    at.sidebar.radio[0].set_value("Coverage").run()
    assert any("snapshot v2" in m.value and "410" in m.value for m in at.main.markdown)


def test_coverage_without_snapshot_says_so(monkeypatch):
    _patch(monkeypatch)
    monkeypatch.setattr(api_client, "coverage", lambda: {**COVERAGE, "snapshot": None})
    at = AppTest.from_file(APP).run()
    at.sidebar.radio[0].set_value("Coverage").run()
    assert not at.exception
    assert any("no snapshot yet" in m.value.lower() for m in at.main.markdown)
