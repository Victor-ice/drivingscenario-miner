import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "contact_sheets.py"


def load_script():
    spec = importlib.util.spec_from_file_location("contact_sheets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_refuses_to_overwrite_a_judging_file(tmp_path, monkeypatch):
    cs = load_script()
    filled = tmp_path / "judging.md"
    filled.write_text("- #1 scene-0001 abc: y\n", encoding="utf-8")

    def no_db():
        raise AssertionError("must stop before touching the database")

    monkeypatch.setattr(cs, "get_settings", no_db)
    assert cs.main([str(tmp_path)]) == 1
    assert filled.read_text(encoding="utf-8") == "- #1 scene-0001 abc: y\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["judging.md"]
