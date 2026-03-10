from pathlib import Path

import config.config as project_config
import config.paths as project_paths


def _to_path(value) -> Path:
    if isinstance(value, Path):
        return value
    return Path(str(value))


REPO_ROOT = project_paths.REPO_ROOT

# Reuse existing config/paths values if they already exist.
UPLOAD_DIR = _to_path(
    getattr(project_paths, "UPLOAD_DIR", getattr(project_config, "UPLOAD_DIR", REPO_ROOT / "uploads"))
)
CHROMA_DIR = _to_path(
    getattr(project_paths, "CHROMA_DIR", getattr(project_config, "CHROMA_DIR", REPO_ROOT / "chroma_db"))
)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
