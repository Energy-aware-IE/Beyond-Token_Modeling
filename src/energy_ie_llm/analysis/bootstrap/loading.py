"""Load per-unit counts, measured energy and stored run-level values of one configuration (worker side)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from energy_ie_llm.analysis.bootstrap.layouts import TaskLayout
from energy_ie_llm.analysis.bootstrap.metrics import DrawMetric, pooled_micro_f1
from energy_ie_llm.analysis.bootstrap.schema import GOLD, ConfigData, PromptFile, StratumData, UnitCounts
from energy_ie_llm.workflow.aggregate_results import MeanMetricsLocator, RunRecord

F1_ATOL = 1e-12
# Bump when cached per-unit counts would change meaning.
CACHE_VERSION = 3


class ConfigLoader:
    """Build a configuration's counts from response files via a task layout."""

    def __init__(self, layout: TaskLayout, metrics: tuple[DrawMetric, ...]) -> None:
        """Bind the task layout and the metrics whose stored values are read for validation."""
        self._layout = layout
        self._metrics = metrics

    @property
    def layout(self) -> TaskLayout:
        """The task layout this loader reads with."""
        return self._layout

    def build(self, runs: tuple[RunRecord, ...]) -> ConfigData:
        """Load all strata and stored run-level metrics of one logical configuration."""
        strata = self._layout.strata(runs[0].artifacts_dir)
        assert all(self._layout.strata(r.artifacts_dir) == strata for r in runs), "strata differ across repetitions"
        return ConfigData(
            task=runs[0].task,
            logical_config_id=runs[0].logical_config_id,
            run_ids=tuple(r.run_id for r in runs),
            prompt_styles=tuple(sorted(runs[0].prompt_styles)),
            strata=tuple(self._stratum(runs, stratum) for stratum in strata),
            stored=self._stored(runs),
        )

    def _prompt_file(self, run: RunRecord, stratum: str, prompt: PromptFile) -> tuple[UnitCounts, float]:
        """Load one response file into per-unit counts (validated against the stored F1) and its energy."""
        rows = self._layout.stratum_rows(json.loads(prompt.path.read_text()), stratum)
        units = self._layout.unit_counts(rows)
        stored = self._layout.stored_stratum(run.artifacts_dir, stratum, prompt)
        recomputed = float(pooled_micro_f1(units.counts.sum(axis=0, dtype=np.int64)))
        assert abs(recomputed - stored.f1) < F1_ATOL, f"F1 mismatch vs stored metric for {prompt.path}"
        return units, stored.energy_corrected

    def _stratum(self, runs: tuple[RunRecord, ...], stratum: str) -> StratumData:
        """Stack one stratum into (prompt, rep, unit, 3) counts and (prompt, rep) energy."""
        per_rep = [self._layout.prompt_files(run.artifacts_dir, stratum) for run in runs]
        for run, files in zip(runs, per_rep, strict=True):
            assert tuple(p.prompt_style for p in files) == tuple(sorted(run.prompt_styles)), (
                f"prompt styles differ: {run.run_id}"
            )

        loaded = [[self._prompt_file(run, stratum, p) for p in files] for run, files in zip(runs, per_rep, strict=True)]
        prints = {units.fingerprint for rep in loaded for units, _ in rep}
        assert len(prints) == 1, f"units differ across prompts/reps in stratum {stratum} of {runs[0].logical_config_id}"

        n_prompts = len(per_rep[0])
        counts = np.stack([np.stack([rep[p][0].counts for rep in loaded]) for p in range(n_prompts)])
        energy = np.array([[rep[p][1] for rep in loaded] for p in range(n_prompts)], dtype=np.float64)
        assert (counts[..., GOLD] == counts[0, 0, :, GOLD]).all(), f"gold counts differ in stratum {stratum}"
        return StratumData(name=stratum, fingerprint=prints.pop(), counts=counts, energy=energy)

    def _stored(self, runs: tuple[RunRecord, ...]) -> dict[str, np.ndarray]:
        """Read the pipeline's per-prompt run-level values, shape (n_prompts, n_reps), per metric."""
        locator = MeanMetricsLocator()
        task = runs[0].task
        payloads = [[json.loads(locator.locate(run, style).read_text()) for run in runs] for style in sorted(runs[0].prompt_styles)]
        return {
            m.name: np.array([[m.stored_value(p, task) for p in row] for row in payloads])
            for m in self._metrics
        }


def source_signature(layout: TaskLayout, runs: tuple[RunRecord, ...]) -> list[list[Any]]:
    """(path, mtime_ns, size) of each run's done marker and every source file the counts depend on.

    A rerun rewrites the marker; a re-evaluation rewrites response or metric files. Either invalidates the cache.
    """
    paths = [path for r in runs for path in (r.done_path, *layout.source_files(r.artifacts_dir))]
    return [[str(path), path.stat().st_mtime_ns, path.stat().st_size] for path in paths]


class CountsCache:
    """Per-configuration ``.npz`` cache of loaded counts, energies and stored metrics."""

    def __init__(self, path: Path, layout: TaskLayout) -> None:
        """Bind the cache file of one configuration and the layout that defines its source files."""
        self._path = path
        self._layout = layout

    def load(self, runs: tuple[RunRecord, ...]) -> ConfigData | None:
        """Return the cached configuration, or None when absent or stale (version, runs, or rewritten runs)."""
        if not self._path.is_file():
            return None
        run_ids = tuple(r.run_id for r in runs)
        with np.load(self._path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"]))
            current = (CACHE_VERSION, list(run_ids), source_signature(self._layout, runs))
            if (meta.get("version"), meta.get("run_ids"), meta.get("sources")) != current:
                return None
            assert meta["logical_config_id"] == runs[0].logical_config_id and meta["task"] == runs[0].task, (
                f"cache {self._path} belongs to another configuration"
            )
            strata = tuple(
                StratumData(name=name, fingerprint=fp, counts=archive[f"counts_{i}"], energy=archive[f"energy_{i}"])
                for i, (name, fp) in enumerate(meta["strata"])
            )
            stored = {name: archive[f"stored_{name}"] for name in meta["stored"]}
        return ConfigData(meta["task"], meta["logical_config_id"], run_ids, tuple(meta["prompt_styles"]), strata, stored)

    def save(self, config: ConfigData, runs: tuple[RunRecord, ...]) -> None:
        """Write the configuration atomically (temp file + rename)."""
        assert config.run_ids == tuple(r.run_id for r in runs), "cached configuration does not match its runs"
        meta = {
            "version": CACHE_VERSION,
            "sources": source_signature(self._layout, runs),
            "task": config.task,
            "logical_config_id": config.logical_config_id,
            "run_ids": list(config.run_ids),
            "prompt_styles": list(config.prompt_styles),
            "strata": [[s.name, s.fingerprint] for s in config.strata],
            "stored": sorted(config.stored),
        }
        arrays = {f"counts_{i}": s.counts for i, s in enumerate(config.strata)}
        arrays |= {f"energy_{i}": s.energy for i, s in enumerate(config.strata)}
        arrays |= {f"stored_{name}": values for name, values in config.stored.items()}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Process-unique temp name: concurrent writers of the same configuration (e.g. two
        # settings tags sharing one cache) must not interleave in one temp file.
        tmp = self._path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(self._path)


class CachedConfigLoader:
    """Serve a configuration from its cache, or build and cache it (process-pool entry point)."""

    def __init__(self, loader: ConfigLoader, cache_dir: Path | None, refresh: bool) -> None:
        """Bind the underlying loader and cache policy (``cache_dir=None`` disables caching)."""
        self._loader = loader
        self._cache_dir = cache_dir
        self._refresh = refresh

    def __call__(self, runs: tuple[RunRecord, ...]) -> ConfigData:
        """Return the configuration of the given repetitions."""
        if self._cache_dir is None:
            return self._loader.build(runs)
        cache = CountsCache(self._cache_dir / runs[0].task / f"{runs[0].logical_config_id}.npz", self._loader.layout)
        cached = None if self._refresh else cache.load(runs)
        if cached is not None:
            return cached
        config = self._loader.build(runs)
        cache.save(config, runs)
        return config
