import argparse
import io

import pytest

from psrc_urbansim.src import cli_utils as cu

CONFIG = {"start_year": 2024, "end_year": 2050, "data_dir": "data", "store": "base.h5"}


@pytest.fixture
def run_dir(tmp_path):
    return cu.create_run_dir(tmp_path, "run_sim")


def readme(run_dir):
    return (run_dir / "README.md").read_text(encoding="utf-8")


def test_run_dirs_are_never_reused(tmp_path):
    dirs = [cu.create_run_dir(tmp_path, "run_sim", "my test") for _ in range(12)]
    assert len(set(dirs)) == 12
    assert dirs[0].name.endswith("_my-test")
    assert dirs[11].name.endswith("_my-test_11")


@pytest.mark.parametrize("text, expected", [
    (None, ""),
    ("???", ""),
    ("land overhead: 10%/20%", "land-overhead-10-20"),
    ("..\\..\\up", "up"),
    ("a" * 39 + " b", "a" * 39),
])
def test_slugify(text, expected):
    assert cu.slugify(text) == expected


def test_arguments():
    parser = argparse.ArgumentParser()
    cu.add_model_run_args(parser)
    args = parser.parse_args(["-c", "configs", "-n", "x", "-m", "some note"])
    assert (args.configs_dir, args.name, args.note) == ("configs", "x", "some note")


def test_note_is_asked_for_only_when_missing_and_interactive(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr("builtins.input", lambda prompt: " typed ")
    monkeypatch.setattr("sys.stdin", Terminal())
    assert cu.get_run_note() == "typed"
    assert cu.get_run_note("given") == "given"
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert cu.get_run_note() == ""


def test_readme_finished_keeps_edits(run_dir):
    note = "caf\u00e9 - **Status:** running"
    cu.write_run_readme(run_dir, CONFIG, "x", note)
    with cu.track_run(run_dir):
        assert "- **Status:** running\n" in readme(run_dir)
        path = run_dir / "README.md"
        path.write_text(readme(run_dir).replace("(fill in after the run)", "worked"), encoding="utf-8")
    text = readme(run_dir)
    assert "- **Status:** finished at" in text
    assert note in text and "worked" in text


@pytest.mark.parametrize("error, status", [
    (ValueError("bad\nC:\\1"), "failed (ValueError: bad C:\\1)"),
    (KeyboardInterrupt(), "interrupted"),
])
def test_readme_records_failure(run_dir, error, status):
    cu.write_run_readme(run_dir, CONFIG)
    with pytest.raises(type(error)):
        with cu.track_run(run_dir):
            raise error
    assert f"- **Status:** {status} at" in readme(run_dir)


def test_readme_without_git(run_dir, monkeypatch):
    monkeypatch.setattr(cu, "_git", lambda *args: None)
    cu.write_run_readme(run_dir, CONFIG)
    assert "Git information not available" in readme(run_dir)


def test_copy_configs(tmp_path, run_dir):
    src = tmp_path / "configs"
    (src / "Old").mkdir(parents=True)
    (src / "settings.yaml").write_text("a: 1")
    (src / "Old" / "old.yaml").write_text("a: 0")
    cu.copy_configs(src, run_dir)
    assert [p.name for p in (run_dir / "configs").iterdir()] == ["settings.yaml"]
