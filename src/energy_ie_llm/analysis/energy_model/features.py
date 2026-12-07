"""Feature terms of the energy model and the ladder of cumulative models.

Every term returns columns that are additive in energy (joules = coefficient x column), so a model is
``E = sum_k beta_k x_k`` over the columns of its terms. Categorical terms shift a token or request cost
for one level against a reference level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_ie_llm.analysis.energy_model.schema import (
    DECODING,
    FILE_TYPE,
    KV_READS,
    KV_READS_WINDOWED,
    MAX_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    N_GEN_TOKENS,
    N_PREEMPTIONS,
    N_PROMPT_CACHED,
    N_PROMPT_COMPUTED,
    N_PROMPT_TOKENS,
    N_REQUESTS,
    NO_CONSTRAINT,
    OUT_PER_RUNNING,
    OUT_SQ_HALF,
    PREEMPT_RECOMPUTE,
    PREFILL_ATTENTION,
    PREFILL_WITH_RECOMPUTE,
    RUNNING_MEAN,
    TIME_S,
)


class FeatureTerm(ABC):
    """Interface: one additive term of the energy model."""

    @abstractmethod
    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the term's columns for the windows (same index, named columns)."""


@dataclass(frozen=True)
class Intercept(FeatureTerm):
    """Fixed energy per window (start-up, tail, idle inside the window)."""

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return a column of ones."""
        return pd.DataFrame({"fixed": np.ones(len(windows))}, index=windows.index)


@dataclass(frozen=True)
class Column(FeatureTerm):
    """One measured count, used as is (requests, prompt tokens, generated tokens)."""

    name: str

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the named column."""
        return windows[[self.name]].astype(float)


@dataclass(frozen=True)
class Attention(FeatureTerm):
    """Input x output interaction (decode-time attention reads) at window level.

    Approximates ``sum_requests T_in * T_out`` by ``N_in * N_out / N_req``; exact only when input
    and output lengths of the requests are uncorrelated.
    """

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return ``N_in * N_out / N_req``."""
        values = windows[N_PROMPT_TOKENS] * windows[N_GEN_TOKENS] / windows[N_REQUESTS]
        return pd.DataFrame({"attention": values.astype(float)}, index=windows.index)


@dataclass(frozen=True)
class BatchSharedDecode(FeatureTerm):
    """Decode cost shared by the running batch: ``N_out / B̄`` with ``B̄ = running_mean``.

    With coefficient ``b`` the decode cost per output token is ``a + b / B̄`` (weights are read once
    per engine step and shared by the ``B̄`` running requests); ``a`` comes from ``Column(n_gen_tokens)``.
    """

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return ``N_out / running_mean``."""
        running = windows[RUNNING_MEAN]
        assert (running > 0).all(), "running_mean must be positive in every window"
        values = windows[N_GEN_TOKENS] / running
        return pd.DataFrame({OUT_PER_RUNNING: values.astype(float)}, index=windows.index)


class ContextProxy(ABC):
    """Interface: mean number of tokens recomputed per preemption in a window (``L̄_ctx``).

    vLLM 0.26 recomputes a preempted request (``num_computed_tokens = 0``) and counts neither the
    recomputed tokens nor the post-preemption prefix-cache lookups in any default exported counter
    (only the opt-in MFU metrics, not enabled in our runs, would), so ``L̄_ctx`` needs a proxy.
    """

    @property
    @abstractmethod
    def label(self) -> str:
        """Short name used in result tables."""

    @abstractmethod
    def tokens(self, windows: pd.DataFrame) -> pd.Series:
        """Return ``L̄_ctx`` per window [tokens]."""


@dataclass(frozen=True)
class UnitContext(ContextProxy):
    """No context: every preemption costs the same (``L̄_ctx = 1``, ``c_pre`` in J per preemption)."""

    @property
    def label(self) -> str:
        """Return the name."""
        return "count only"

    def tokens(self, windows: pd.DataFrame) -> pd.Series:
        """Return ones."""
        return pd.Series(1.0, index=windows.index)


@dataclass(frozen=True)
class PromptOutputContext(ContextProxy):
    """``L̄_ctx = prompt part per request + output_share x output tokens per request``.

    ``prompt`` is ``n_prompt_tokens`` (whole prompt recomputed) or ``n_prompt_tokens_computed`` (the
    shared prefix stays in the prefix cache; in full-attention layers it is held by the other running
    requests, sliding-window and recurrent-state layers may lose it); ``output_share`` is
    the mean fraction of the output generated before the preemption (0, 0.5 or 1). The proxy is
    not decided (``docs/handoff/decisions.md``, 2026-11-13): the default (computed prompt, no output)
    is a placeholder; the maintainer's prefill/decode split uses computed prompt + 0.5 output.
    """

    prompt: str = N_PROMPT_COMPUTED
    output_share: float = 0.0

    def __post_init__(self) -> None:
        """Check the prompt column and the output share."""
        assert self.prompt in (N_PROMPT_TOKENS, N_PROMPT_COMPUTED), f"unknown prompt column {self.prompt}"
        assert 0.0 <= self.output_share <= 1.0, "output_share must lie in [0, 1]"

    @property
    def label(self) -> str:
        """Return e.g. ``computed prompt + 0.5 output``."""
        prompt = "computed prompt" if self.prompt == N_PROMPT_COMPUTED else "full prompt"
        return f"{prompt} + {self.output_share:g} output"

    def tokens(self, windows: pd.DataFrame) -> pd.Series:
        """Return the per-request prompt part plus the share of the per-request output."""
        requests = windows[N_REQUESTS]
        assert (requests > 0).all(), "every window needs requests"
        values = (windows[self.prompt] + self.output_share * windows[N_GEN_TOKENS]) / requests
        assert values.notna().all(), f"{self.prompt} has missing values (drop windows without a cached share)"
        return values.astype(float)


@dataclass(frozen=True)
class PreemptionRecompute(FeatureTerm):
    """Recompute after preemption: ``N_pre x L̄_ctx`` tokens (coefficient ``c_pre`` in J/token)."""

    proxy: ContextProxy

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return ``preemptions x proxy.tokens``."""
        values = windows[N_PREEMPTIONS] * self.proxy.tokens(windows)
        return pd.DataFrame({PREEMPT_RECOMPUTE: values.astype(float)}, index=windows.index)


@dataclass(frozen=True)
class KvReads(FeatureTerm):
    """KV tokens read by decode: ``Σ_r (T_in,r·T_out,r + T_out,r² / 2)`` (coefficient ``c_kv``, J/token²).

    The prompt part is approximated at window level by ``N_in·N_out/N_req`` (exact only when input and
    output lengths are uncorrelated; per-request prompt lengths are not stored); the generated part
    ``Σ_r T_out,r² / 2`` is exact from per-request output lengths (``request_tokens.py``).
    """

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return ``N_in·N_out/N_req + out_sq_half``."""
        assert OUT_SQ_HALF in windows.columns, f"{OUT_SQ_HALF} missing: read the per-request output lengths first"
        prompt_part = windows[N_PROMPT_TOKENS] * windows[N_GEN_TOKENS] / windows[N_REQUESTS]
        return pd.DataFrame({KV_READS: (prompt_part + windows[OUT_SQ_HALF]).astype(float)}, index=windows.index)


@dataclass(frozen=True)
class KvLayout:
    """KV layout of one LLM for decode reads: share of per-token KV read in full-attention layers and window.

    ``full_share`` is the fraction of the KV elements read per context token that sit in full-attention
    layers; the rest sit in sliding-window layers that read at most ``window`` tokens (``None``: no
    sliding layers). Values come from ``docs/architectures/<model>.md`` (layer types, K/V projection shapes).
    """

    full_share: float
    window: int | None = None

    def __post_init__(self) -> None:
        """Check the share and the window."""
        assert 0.0 < self.full_share <= 1.0, "full_share must lie in (0, 1]"
        assert (self.window is None) == (self.full_share == 1.0), "a window is needed exactly when some layers slide"
        assert self.window is None or self.window > 0, "window must be positive"


def sliding_steps(prompt: np.ndarray, output: np.ndarray, window: int) -> np.ndarray:
    """Return ``Σ_{t=0}^{T_out−1} min(T_in + t, W)`` per request (tokens read by one sliding layer)."""
    below = np.clip(np.minimum(output, window - prompt), 0, None)
    unclipped = below * prompt + below * (below - 1) / 2
    return unclipped + (output - below) * window


@dataclass(frozen=True)
class WindowedKvReads(FeatureTerm):
    """Decode KV reads with sliding-window layers capped at their window (rung L3w).

    ``full_share · (N_in·N_out/N_req + Σ_r T_out,r²/2) + (1 − full_share) · N_req · S(T̄_in, T̄_out, W)``,
    with ``S`` from ``sliding_steps`` on the window's mean prompt and output length per request (per-request
    prompt lengths are not stored). For an LLM without sliding layers it equals ``KvReads``.
    """

    layouts: Mapping[str, KvLayout]

    def __post_init__(self) -> None:
        """Store the layouts as KvLayout objects (a config passes mappings)."""
        layouts = {str(model): layout if isinstance(layout, KvLayout) else KvLayout(**layout) for model, layout in dict(self.layouts).items()}
        object.__setattr__(self, "layouts", layouts)

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the window-capped KV reads per window."""
        missing = sorted(set(windows[MODEL]) - set(self.layouts))
        assert not missing, f"no KV layout for {missing}"
        full = KvReads().columns(windows)[KV_READS]
        values = pd.Series(np.nan, index=windows.index)
        for model, part in windows.groupby(MODEL):
            layout = self.layouts[str(model)]
            values[part.index] = full[part.index] if layout.window is None else self._mixed(part, full[part.index], layout)
        return pd.DataFrame({KV_READS_WINDOWED: values.astype(float)}, index=windows.index)

    @staticmethod
    def _mixed(part: pd.DataFrame, full: pd.Series, layout: KvLayout) -> pd.Series:
        """Return the full-share mix of uncapped reads and window-capped reads."""
        requests = part[N_REQUESTS].to_numpy(float)
        prompt, output = part[N_PROMPT_TOKENS].to_numpy(float) / requests, part[N_GEN_TOKENS].to_numpy(float) / requests
        capped = requests * sliding_steps(prompt, output, int(layout.window))
        return layout.full_share * full + (1.0 - layout.full_share) * pd.Series(capped, index=part.index)


@dataclass(frozen=True)
class PrefillAttention(FeatureTerm):
    """Prefill attention over the context: ``N_in^comp · (T̄_in − T̄_comp / 2)`` [token²] (exploratory).

    Each computed prompt token attends to the cached prefix and to the computed tokens before it, so a
    request costs about ``T_comp · (T_in − T_comp / 2)``; at window level with the mean prompt ``T̄_in``
    and mean computed prompt ``T̄_comp`` per request (per-request prompt lengths are not stored).
    """

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the computed prompt tokens times their mean attended context."""
        requests = windows[N_REQUESTS]
        computed = windows[N_PROMPT_COMPUTED]
        context = windows[N_PROMPT_TOKENS] / requests - computed / (2 * requests)
        return pd.DataFrame({PREFILL_ATTENTION: (computed * context).astype(float)}, index=windows.index)


@dataclass(frozen=True)
class ActiveTime(FeatureTerm):
    """Measured active time of the window [s]; its coefficient is a static power ``P_static`` [W].

    Option 3 (``E = P_static · T + work terms``) is explanatory, not predictive: ``T`` is an outcome of
    the run. Compare the fitted ``P_static`` with the measured loaded-idle power ``P_idle``.
    """

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the window's active time."""
        return windows[[TIME_S]].astype(float)


@dataclass(frozen=True)
class CachedPrompt(FeatureTerm):
    """Prompt tokens served from the prefix cache: ``N_in − N_in^comp`` (option 1's ``c_cache``)."""

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the cached prompt tokens."""
        cached = windows[N_PROMPT_TOKENS] - windows[N_PROMPT_COMPUTED]
        assert (cached >= -0.5).all(), "computed prompt tokens exceed the prompt tokens"
        return pd.DataFrame({N_PROMPT_CACHED: cached.astype(float)}, index=windows.index)


@dataclass(frozen=True)
class PrefillWithRecompute(FeatureTerm):
    """Computed prompt tokens plus recomputed tokens, one coefficient: ``c_pre = c_in`` (rung L4c)."""

    proxy: ContextProxy

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return ``N_in^comp + N_pre · L̄_ctx``."""
        values = windows[N_PROMPT_COMPUTED] + windows[N_PREEMPTIONS] * self.proxy.tokens(windows)
        return pd.DataFrame({PREFILL_WITH_RECOMPUTE: values.astype(float)}, index=windows.index)


@dataclass(frozen=True)
class LevelShift(FeatureTerm):
    """Extra cost of one or more levels of a categorical column, applied to a count column.

    Example: ``LevelShift("file_type", "json", ("dst", "yaml"), "n_gen_tokens")`` gives each generated
    token of DST and YAML outputs its own extra cost against the reference format.
    """

    factor: str
    reference: str | int
    levels: tuple[str | int, ...]
    count: str

    def __post_init__(self) -> None:
        """Store the levels as a tuple (a config passes a list)."""
        object.__setattr__(self, "levels", tuple(self.levels))

    def columns(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return ``count * [factor == level]`` per level (all zero when a level is absent).

        Every observed value must be the reference or a listed level, so an unexpected level
        (e.g. a new backend) fails instead of being pooled with the reference.
        """
        assert self.factor in windows.columns, f"unknown factor {self.factor}"
        unexpected = set(windows[self.factor].unique()) - {self.reference, *self.levels}
        assert not unexpected, f"{self.factor}: levels {sorted(map(str, unexpected))} are neither reference nor shifted"
        return pd.DataFrame(
            {
                f"{self.count}|{self.factor}={level}": (windows[self.count] * (windows[self.factor] == level)).astype(float)
                for level in self.levels
            },
            index=windows.index,
        )


# Rung families: ladder rungs, literature baselines, exploratory and diagnostic rungs (scored, never in a
# verdict), and explanatory rungs (use measured outcomes such as time: coefficients only, never scored
# on held-out data).
EXPLANATORY = "explanatory"
RUNG_FAMILIES = ("ladder", "baseline", "exploratory", "diagnostic", EXPLANATORY)


@dataclass(frozen=True)
class Rung:
    """One model of the ladder: a name, its terms and how it is judged.

    ``parent`` is the rung it extends (its held-out error is compared with the parent's);
    ``judged_on`` names the evaluations that decide whether its added term stays (e.g. the
    preemption term cannot be judged on a held-out task, since preemptions occur almost only in
    RE); ``serving_grid_only`` rungs need several serving cells and are not fitted on one cell;
    ``family`` (one of ``RUNG_FAMILIES``) separates the ladder from the literature baselines, from
    exploratory or diagnostic rungs, and from explanatory rungs, which use a measured outcome (time) and
    are therefore fitted for their coefficients only, never scored on held-out windows; ``explored_on`` names evaluations reported for the rung as exploratory
    (shown in the report, never part of its verdict).
    """

    name: str
    terms: tuple[FeatureTerm, ...]
    parent: str | None = None
    judged_on: tuple[str, ...] = ()
    serving_grid_only: bool = False
    family: str = "ladder"
    explored_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Store sequences as tuples (a config passes lists) and check the rung."""
        object.__setattr__(self, "terms", tuple(self.terms))
        object.__setattr__(self, "judged_on", tuple(self.judged_on))
        object.__setattr__(self, "explored_on", tuple(self.explored_on))
        assert not set(self.judged_on) & set(self.explored_on), f"{self.name}: an evaluation is both judged and explored"
        assert self.family in RUNG_FAMILIES, f"{self.name}: family must be one of {RUNG_FAMILIES}"
        assert self.family != EXPLANATORY or not (self.judged_on or self.explored_on), f"{self.name}: explanatory rungs are never judged"
        assert self.terms, f"{self.name}: a rung needs terms"
        assert all(isinstance(term, FeatureTerm) for term in self.terms), f"{self.name}: every term must be a FeatureTerm"

    def design(self, windows: pd.DataFrame) -> pd.DataFrame:
        """Return the design matrix of the rung."""
        frames = [term.columns(windows) for term in self.terms]
        design = pd.concat(frames, axis=1)
        assert design.columns.is_unique, f"{self.name}: duplicate feature columns"
        return design


def cumulative_ladder(steps: Sequence[tuple[str, Sequence[FeatureTerm]]]) -> tuple[Rung, ...]:
    """Return rungs whose terms accumulate step by step."""
    return tuple(
        Rung(name, tuple(term for _, added in steps[: index + 1] for term in added),
             parent=steps[index - 1][0] if index else None)
        for index, (name, _) in enumerate(steps)
    )


def rung_named(ladder: Sequence[Rung], name: str) -> Rung:
    """Return the rung called ``name``."""
    matches = [rung for rung in ladder if rung.name == name]
    assert len(matches) == 1, f"rung {name!r} not found once in {[rung.name for rung in ladder]}"
    return matches[0]


@dataclass(frozen=True)
class ServingReference:
    """Reference serving cell of the ladder's serving shifts (also the baseline cell of the CLI)."""

    max_num_seqs: int = 512
    max_num_batched_tokens: int = 16384


def default_ladder(reference: ServingReference | None = None) -> tuple[Rung, ...]:
    """Return the ladder S0..S5: affine, prefill, attention, format, decoding backend, serving.

    S0 is the affine request/output-token model; S1 adds prompt tokens; S2 adds a window-level
    analogue of the input x output interaction of Wilkins et al. 2024 (their per-query model has no
    fixed or per-request term; page citation pending verification);
    S3-S5 add format, backend and serving shifts of the token costs (references: JSON,
    unconstrained, and the serving cell ``reference``).
    """
    reference = reference or ServingReference()
    # The serving levels are the B0 grid around the reference cell.
    seqs = tuple(level for level in (256, 512, 768) if level != reference.max_num_seqs)
    batched = tuple(level for level in (8192, 16384, 32768) if level != reference.max_num_batched_tokens)
    return cumulative_ladder(
        (
            ("S0 affine", (Intercept(), Column(N_REQUESTS), Column(N_GEN_TOKENS))),
            ("S1 +prompt tokens", (Column(N_PROMPT_TOKENS),)),
            ("S2 +attention", (Attention(),)),
            ("S3 +format", (LevelShift(FILE_TYPE, "json", ("dst", "yaml"), N_GEN_TOKENS),)),
            ("S4 +decoding backend", (LevelShift(DECODING, NO_CONSTRAINT, ("xgrammar", "guidance"), N_GEN_TOKENS),)),
            (
                "S5 +serving",
                (
                    LevelShift(MAX_NUM_SEQS, reference.max_num_seqs, seqs, N_GEN_TOKENS),
                    LevelShift(MAX_BATCHED_TOKENS, reference.max_num_batched_tokens, batched, N_PROMPT_TOKENS),
                ),
            ),
        )
    )


class Ladder(ABC):
    """Interface: the rungs to fit and score (selected in ``config/analysis/energy_model.yaml``)."""

    @property
    @abstractmethod
    def rungs(self) -> tuple[Rung, ...]:
        """Return the rungs, parents before children."""


def check_ladder(rungs: Sequence[Rung]) -> tuple[Rung, ...]:
    """Return the rungs after checking unique names and that every parent comes earlier."""
    names = [rung.name for rung in rungs]
    assert rungs and len(names) == len(set(names)), f"ladder needs unique rung names: {names}"
    for index, rung in enumerate(rungs):
        assert rung.parent is None or rung.parent in names[:index], f"{rung.name}: parent {rung.parent!r} must come earlier"
    return tuple(rungs)


@dataclass(frozen=True)
class ConfiguredLadder(Ladder):
    """Rungs listed in the config, each with its full term list, parent and judging evaluations."""

    configured: tuple[Rung, ...]

    def __post_init__(self) -> None:
        """Check the configured rungs."""
        object.__setattr__(self, "configured", check_ladder(tuple(self.configured)))

    @property
    def rungs(self) -> tuple[Rung, ...]:
        """Return the configured rungs."""
        return self.configured


@dataclass(frozen=True)
class LegacyLadder(Ladder):
    """The 2026-11-12 ladder S0..S5 (``default_ladder``) around a reference serving cell."""

    max_num_seqs: int = 512
    max_num_batched_tokens: int = 16384

    @property
    def rungs(self) -> tuple[Rung, ...]:
        """Return S0..S5; S5 (serving shifts) needs a serving grid."""
        rungs = default_ladder(ServingReference(self.max_num_seqs, self.max_num_batched_tokens))
        return check_ladder(
            tuple(Rung(rung.name, rung.terms, rung.parent, serving_grid_only=rung.name == LEGACY_SERVING_RUNG) for rung in rungs)
        )


LEGACY_SERVING_RUNG = "S5 +serving"
