"""Repository environment access for the shared data workspace.

``DATA_ROOT`` is the single canonical name for the shared data workspace and is
required: there is no repo-relative fallback. This module is the one place that
reads it, so every entry point resolves the same path.

``ANALYSIS_DATA_ROOT`` is the root analysis outputs are written under
(``<root>/outputs/analysis``). It is separate because studies may run on a
filesystem the analysis host cannot see (``the run filesystem``), while analysis output
always lives on ``the analysis filesystem``; it is required as well.

``MAIN_DATA_ROOT`` (optional) is the maintainer's workspace that agent sessions read study outputs
from while writing under their own ``DATA_ROOT``; ``read_data_root_from_env`` falls back to
``DATA_ROOT`` when it is unset.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

DATA_ROOT_ENV_VAR = "DATA_ROOT"
ANALYSIS_DATA_ROOT_ENV_VAR = "ANALYSIS_DATA_ROOT"
# Read-only root of the maintainer's study outputs.
MAIN_DATA_ROOT_ENV_VAR = "MAIN_DATA_ROOT"
DOTENV_PATH = ".env"


def load_environment() -> None:
    """Load repository-local environment variables from ``.env``."""
    # Existing process environment wins over the .env file (python-dotenv default).
    load_dotenv(dotenv_path=DOTENV_PATH)


def data_root_from_env() -> Path:
    """Return the shared data root configured through ``DATA_ROOT``.

    Returns:
        Absolute path of the shared data workspace.
    """
    value = os.environ.get(DATA_ROOT_ENV_VAR)
    assert value, f"{DATA_ROOT_ENV_VAR} must be set in .env (see .env.example)"
    return Path(value)


def read_data_root_from_env() -> Path:
    """Return the root studies are read from: ``MAIN_DATA_ROOT`` if set, else ``DATA_ROOT``.

    Agent sessions write under ``DATA_ROOT`` (the agent root) but read the maintainer's study
    outputs through ``MAIN_DATA_ROOT``; outside agent sessions both are the same workspace.

    Returns:
        Absolute path of the workspace whose ``outputs/runs`` are read.
    """
    value = os.environ.get(MAIN_DATA_ROOT_ENV_VAR)
    root = Path(value) if value else data_root_from_env()
    assert root.is_absolute(), f"study read root must be absolute, got {root}"
    return root


def analysis_root_from_env() -> Path:
    """Return the analysis output directory, ``$ANALYSIS_DATA_ROOT/outputs/analysis``.

    Returns:
        Absolute path under which every study's analysis outputs are written.
    """
    value = os.environ.get(ANALYSIS_DATA_ROOT_ENV_VAR)
    assert value, f"{ANALYSIS_DATA_ROOT_ENV_VAR} must be set in .env (see .env.example)"
    assert Path(value).is_absolute(), f"{ANALYSIS_DATA_ROOT_ENV_VAR} must be an absolute path, got {value!r}"
    return Path(value) / "outputs" / "analysis"


def analysis_study_dir(manifest: Path) -> Path:
    """Return a study's analysis directory, ``$ANALYSIS_DATA_ROOT/outputs/analysis/<study>``.

    Args:
        manifest: The study's ``outputs/manifests/<study>/sweep.tsv``; its parent names the study.

    Returns:
        The directory the analysis CLIs write the study's default outputs under.
    """
    load_environment()
    return analysis_root_from_env() / manifest.parent.name
