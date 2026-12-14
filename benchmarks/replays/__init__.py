"""Source and data paths for experiment replays."""

from pathlib import Path


_SOURCES = Path(__file__).resolve().parent
_ARTIFACTS = _SOURCES.with_name("results")


def artifact_path(source_file):
    """Mirror a replay module's path in the local artifact directory."""
    return _ARTIFACTS / Path(source_file).resolve().relative_to(_SOURCES)


def replay_source(artifact_file):
    """Resolve a historical driver name to its tracked source file."""
    return _SOURCES / Path(artifact_file).absolute().relative_to(_ARTIFACTS)
