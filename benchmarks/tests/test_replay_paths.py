from pathlib import Path

from benchmarks import replays
from benchmarks.replays import artifact_path, replay_source


def test_replay_source_and_local_artifact_directories_are_distinct():
    script = Path(__file__).resolve().parents[1] / "replays" / "example" / "replay.py"
    artifact = artifact_path(script)

    assert artifact == script.parents[2] / "results" / "example" / "replay.py"
    assert replay_source(artifact) == script


def test_source_lookup_preserves_a_symlinked_artifact_directory(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    storage.mkdir()
    results = tmp_path / "results"
    results.symlink_to(storage, target_is_directory=True)
    source = tmp_path / "replays"
    monkeypatch.setattr(replays, "_ARTIFACTS", results)
    monkeypatch.setattr(replays, "_SOURCES", source)

    assert replay_source(results / "example" / "replay.py") == source / "example" / "replay.py"
