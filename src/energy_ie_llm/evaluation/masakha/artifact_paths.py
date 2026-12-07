"""Artifact path helpers for MasakhaNER evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MasakhaArtifactPaths:
    """Stable artifact directories for one MasakhaNER evaluator run."""

    root: Path
    generated_results_dir: Path
    metrics_dir: Path
    telemetry_dir: Path

    def ensure_directories(self) -> None:
        """Create the artifact root and stable Masakha support directories."""
        self.root.mkdir(parents=True, exist_ok=True)
        self.generated_results_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)


def build_masakha_artifact_paths(artifacts_dir: str | Path) -> MasakhaArtifactPaths:
    """Return the flat Masakha artifact layout rooted at ``ARTIFACTS_DIR``."""
    assert str(artifacts_dir), "artifacts_dir must be non-empty"
    root = Path(artifacts_dir)
    return MasakhaArtifactPaths(
        root=root,
        generated_results_dir=root / "generated_results",
        metrics_dir=root / "masakha_metrics",
        telemetry_dir=root / "telemetry",
    )
