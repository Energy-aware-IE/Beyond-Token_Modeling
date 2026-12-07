"""ICS 2027 paper figures and tables, built only from the committed analysis outputs under ``data/`` (no GPU, no runs).

Each artifact is a ``PaperArtifact`` that names its inputs, checks them and writes one PDF (+ PNG preview) or one
LaTeX table. Single ACM column (3.33 in) unless stated. Colours: reference categorical order (blue, orange, aqua,
yellow) for identity, grey for context, text inks for labels; every multi-series panel has a legend.

* ``cb_schedule`` (§2): schematic (not data) of continuous batching: prefix hit, prefill, decode, preemption and
  recomputation over engine steps;
* ``rq1_ladder``  (§4): mean cell error on a held-out task with CI: published forms, their extensions, our equation by term;
* ``rq1_predictive`` (§4): error with measured inputs vs inputs estimated before the run (the data of ``tab_predictive``);
* ``rq2_formats`` (§5): F0 format arms vs plain JSON: DST's predicted change split by equation term (arithmetic means
  of run sums, so the stack is the arithmetic predicted change) next to the measured change (ratio of geometric means,
  90 % t interval); the grammar arm's measured vs predicted change;
* ``rq1_prefill_share`` (§4.3): prefill and decode share of the GPU energy per task with tokens per request;
* ``tab_prefill_share`` (§4.3): tokens per request and prefill share of the predicted energy per task;
* ``rq2_tokens`` (§5): DST and grammar against JSON, all 32 contrasts: output-token change and predicted change vs
  measured energy change (formats act through the tokens);
* ``tab_two_ways`` (§5): example runs whose energy changes through a shorter run (static) or less work (dynamic);
* ``rq2_serving`` (§5): every plain-JSON serving cell vs the default: energy change against run-time change, with
  the band of idle power x run-time change (no change in work);
* ``rq4_bfcl``    (§7): frozen IE equation on the BFCL grid: signed error per cell with 90 % t interval;
* ``node_boundary`` (§8): node / GPU energy over the active windows of X0, and the placement example (GPU vs node);
* ``tab_rq1``, ``tab_formats``: LaTeX tables (booktabs, loaded by acmart);
* ``tab_rq1_point``, ``tab_predictive_point``: the same two tables without the confidence intervals (as before
  2026-11-28), kept beside the interval versions;
* ``tab_predictive`` (§4): the final rung with measured inputs (explanation) vs inputs estimated before the run from a
  50-request pilot and the KV capacity (prediction), on new serving cells, a new task and BFCL;
* ``tab_setup`` (§3): tasks (dataset, languages, requests per run, metric) and the served LLMs, grid and repetitions,
  counted from the B0 and BFCL windows;
* ``tab_main`` (after §5): per LLM x task token profile, prefill share, held-out-task error, format / grammar
  changes, serving spread and the energy / TPOT trade-off;
* ``tab_boundary`` (§8): each RQ's headline at the GPU, allocation and node boundary (``2026-11-26_boundary``).

    uv run python scripts/ics2027_figures.py --output-dir paper/ics2027 [--only rq1_ladder rq2_formats ...]
"""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from energy_ie_llm.analysis.energy_model.config import DEFAULT_CONFIG, load_config  # noqa: E402
from energy_ie_llm.analysis.energy_model.predictive_uncertainty import (
    ClusterBootstrap,  # noqa: E402
)

LLM = {"gemma-4-E4B-it": "Gemma-E4B", "gemma-4-12B-it": "Gemma-12B", "qwen-3.5-35B-A3B": "Qwen-35B",
       "llama-3-3-70B-it": "Llama-70B"}
# One colour per LLM, shared by the figures that compare LLMs (validated categorical order, darkened for print).
LLM_COLOR = dict(zip(LLM, ("#257de0", "#d2541b", "#00856b", "#8e44ad"), strict=True))
TASK = {"ner": "NER", "masakha": "MasakhaNER", "ee": "EE", "re": "RE"}
FORMAT = {("json", "none"): "JSON", ("dst", "none"): "DST", ("json", "xgrammar"): "JSON+grammar"}


@dataclass(frozen=True)
class Style:
    """Shared print style: text inks, recessive grid, reference categorical slots and one column width."""

    text: str = "#333333"
    muted: str = "#8c8c8c"
    grid: str = "#e5e5e5"
    series: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600")
    column_in: float = 3.33

    def apply(self) -> None:
        """Set the matplotlib defaults every figure shares."""
        plt.rcParams.update({"font.size": 6.5, "font.family": "sans-serif", "axes.edgecolor": self.text,
                             "axes.labelcolor": self.text, "xtick.color": self.text, "ytick.color": self.text,
                             "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                             "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42, "legend.frameon": False})

    def clean(self, ax: plt.Axes, zero: str | None = None) -> None:
        """Drop the top / right spines and draw the zero line of a change axis."""
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if zero == "x":
            ax.axvline(0, color=self.grid, lw=0.8, zorder=0)
        if zero == "y":
            ax.axhline(0, color=self.grid, lw=0.8, zorder=0)


@dataclass(frozen=True)
class Selection:
    """The analysis choices the figures show, read from the energy-model config (decisions register)."""

    final_rung: str
    estimator: str

    @classmethod
    def from_config(cls) -> Selection:
        """Return the config's final rung and the class name of its main estimator."""
        config = load_config(DEFAULT_CONFIG)
        assert config.final_rung, "config has no final_rung"
        return cls(config.final_rung, str(config.estimator["_target_"]).rsplit(".", 1)[-1])


class PaperArtifact(ABC):
    """One figure or table of the paper: reads its inputs, asserts their shape, writes one file."""

    name: str

    def __init__(self, data: Path, style: Style, selection: Selection) -> None:
        """Keep the repository data root, the shared style and the config's analysis choices."""
        self.data, self.style, self.selection = data, style, selection

    @abstractmethod
    def write(self, output_dir: Path) -> Path:
        """Build the artifact under ``output_dir`` and return its path."""

    def read(self, relative: str) -> pd.DataFrame:
        """Read one committed analysis CSV under the data root (fails if it is missing)."""
        path = self.data / relative
        assert path.is_file(), f"missing input {path}"
        return pd.read_csv(path, low_memory=False)


class PaperFigure(PaperArtifact):
    """A figure saved as PDF (for LaTeX) and PNG (preview)."""

    def save(self, fig: plt.Figure, output_dir: Path) -> Path:
        """Save ``fig`` as ``figures/<name>.pdf`` and ``.png`` and close it."""
        path = output_dir / "figures" / f"{self.name}.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"), dpi=220)
        plt.close(fig)
        return path


class PaperTable(PaperArtifact):
    """A LaTeX table body saved as ``tables/<name>.tex``."""

    def save(self, latex: str, output_dir: Path) -> Path:
        """Write the table source."""
        path = output_dir / "tables" / f"{self.name}.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(latex)
        return path


def signed(value: float, digits: int = 1) -> str:
    """Signed number for LaTeX: typographic minus, no negative zero."""
    rounded = round(float(value), digits)
    text = f"{abs(rounded):.{digits}f}"
    return text if rounded == 0 else (f"+{text}" if rounded > 0 else f"$-${text}")


def assert_within(values: pd.Series | np.ndarray, low: float, high: float, what: str) -> None:
    """Fail if a fixed axis range would clip data."""
    values = np.asarray(values, dtype=float)
    assert values.min() >= low and values.max() <= high, f"{what}: {values.min():.1f}..{values.max():.1f} outside axis"


def thousands(value: float) -> str:
    """Integer with a LaTeX thousands separator."""
    return f"{int(value):,}".replace(",", "{,}")


def llm_task(model: str, task: str) -> str:
    """Row label 'LLM task'."""
    return f"{LLM[model]} {TASK[task]}"


def row_order(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """LLM (small to large) x task order of the (model, task) pairs present in ``frame``."""
    present = set(zip(frame["model"], frame["task"], strict=True))
    assert {m for m, _ in present} <= set(LLM) and {t for _, t in present} <= set(TASK), "unlabelled LLM or task"
    return [(m, t) for m in LLM for t in TASK if (m, t) in present]


# ---------------------------------------------------------------- §2


@dataclass(frozen=True)
class Block:
    """One run of cells in the schedule schematic: request row, first step, number of steps and kind."""

    row: int
    start: float
    steps: float
    kind: str


class CbSchedule(PaperFigure):
    """Schematic (not data) of continuous batching in vLLM: requests x engine steps with prefix-cache hit, prefill,
    decode, a preemption and the recomputation of the prompt; the row below counts the running requests per step."""

    name = "cb_schedule"
    # Five requests over ten engine steps. Request 3 is preempted after step 4; vLLM puts a preempted request at the
    # head of the waiting queue, so it resumes (recomputes its prompt, step 7) before the waiting request 5 (step 8).
    schedule = (
        Block(0, 0, 0.45, "cached"), Block(0, 0.45, 0.55, "prefill"), Block(0, 1, 5, "decode"),
        Block(1, 0, 1, "prefill"), Block(1, 1, 8, "decode"),
        Block(2, 1, 1, "prefill"), Block(2, 2, 2, "decode"), Block(2, 6, 1, "recompute"), Block(2, 7, 3, "decode"),
        Block(3, 2, 1, "prefill"), Block(3, 3, 7, "decode"),
        Block(4, 7, 0.45, "cached"), Block(4, 7.45, 0.55, "prefill"), Block(4, 8, 2, "decode"),
    )
    rows, steps = 5, 10

    def kinds(self) -> dict[str, tuple[str, str, str | None]]:
        """Colour, legend label and hatch per block kind; the recomputation is a prefill and shares its colour."""
        s = self.style
        return {"cached": ("#dcdcdc", "prompt prefix from cache", None), "prefill": (s.series[1], "prefill", None),
                "decode": (s.series[0], "decode: one token per step", None),
                "recompute": ("white", "recomputation after preemption", "//////")}

    def running(self) -> list[int]:
        """Number of requests running in each engine step, counted from the schedule."""
        counts = [len({b.row for b in self.schedule if b.start < step + 1 and b.start + b.steps > step})
                  for step in range(self.steps)]
        assert max(counts) <= self.rows and min(counts) > 0, "schedule has an empty or overfull step"
        return counts

    def draw_blocks(self, ax: plt.Axes) -> None:
        """Draw every block with a small gap at step boundaries (a cached prefix and its prefill share one step)."""
        kinds = self.kinds()
        for block in self.schedule:
            colour, _, hatch = kinds[block.kind]
            end = block.start + block.steps
            left = block.start + (0.05 if block.start == int(block.start) else 0.0)
            right = end - (0.05 if end == int(end) else 0.0)
            ax.add_patch(Rectangle((left, block.row + 0.2), right - left, 0.6, facecolor=colour, hatch=hatch,
                                   edgecolor=self.style.series[1] if hatch else "none", linewidth=0.6))

    def write(self, output_dir: Path) -> Path:
        """Gantt-style schematic in one column with the batch size per step and a two-row legend."""
        s = self.style
        fig, ax = plt.subplots(figsize=(s.column_in, 1.95))
        self.draw_blocks(ax)
        ax.text(5.0, 2.5, "preempted:\nKV cache full", ha="center", va="center", fontsize=5.5, color=s.text)
        ax.annotate("", xy=(6.9, 4.5), xytext=(1.1, 4.5), arrowprops={"arrowstyle": "->", "color": s.muted, "lw": 0.6})
        ax.text(4.0, 4.5, "waits in queue", ha="center", va="center", fontsize=5.5, color=s.muted,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        for step, count in enumerate(self.running()):
            ax.text(step + 0.5, self.rows + 0.35, str(count), ha="center", va="center", color=s.text)
        ax.text(-0.15, self.rows + 0.35, "running", ha="right", va="center", color=s.muted)
        ax.set_xlim(0, self.steps)
        ax.set_ylim(self.rows + 0.7, 0)
        ax.set_yticks([r + 0.5 for r in range(self.rows)], [f"request {r + 1}" for r in range(self.rows)])
        ax.set_xticks([step + 0.5 for step in range(self.steps)], [str(step + 1) for step in range(self.steps)])
        ax.set_xlabel("engine step (one forward pass over the whole batch)")
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        handles = [Patch(facecolor=c, hatch=h, edgecolor=s.series[1] if h else c, linewidth=0.6, label=label)
                   for c, label, h in self.kinds().values()]
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6, handlelength=1.6, columnspacing=1.2)
        fig.tight_layout(rect=(0, 0.13, 1, 1), pad=0.3)
        return self.save(fig, output_dir)


# ---------------------------------------------------------------- RQ1


class Rq1Ladder(PaperFigure):
    """Error on a held-out task with its interval: published forms, their extensions, our equation term by term.

    Main check of the paper (decisions register 2026-11-30): mean cell error, held-out task, B0, with the 90 %
    LLM x task cluster interval. Open markers read the measured run time of the run whose energy they estimate.
    """

    name = "rq1_ladder"
    source = "energy_model/2026-11-14_ladder2/cell_errors.csv"
    evaluation = "held-out task"
    draws, seed = 2000, 0
    extension_color, line_gap = "#d2541b", 0.62
    timed = frozenset({"P Niu", "P Niu + prompt", "P Ours + time + c0"})

    @property
    def groups(self) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
        """Row groups: heading and (rung, label) rows; the first two come from the table of published forms."""
        return (
            ("As published", (
                ("B Wilkins + c0", "Wilkins: token-product"),
                ("P Vellaisamy step (measured steps)", "Vellaisamy: decode-step"),
                ("P Niu", "Niu: work\u2013time"), ("P Luo", "Luo: step-sharing"))),
            ("With our extensions", (
                ("P Niu + prompt", "Niu: work\u2013time\n+ computed prompt"),
                ("P Niu + prompt (time predicted)", "Niu: work\u2013time\n+ computed prompt\n+ estimated time"),
                ("P Luo + prefix cache", "Luo: step-sharing\n+ computed prompt"))),
            ("Our equation, by term", (
                ("S1 base", "Base (all prompt tokens)"), ("L1 computed prompt (H5)", "+ computed prompt"),
                ("L2 batch-shared decode (H7)", "+ shared decode steps"), ("L3 KV reads (H8)", "+ KV-cache reads"),
                (self.selection.final_rung, "Ours: + recomputation\nafter preemption"),
                ("P Ours + time + c0", "Ours + run time"))))

    def ladder_errors(self) -> pd.DataFrame:
        """Return mean and cluster interval of the ladder rungs (bootstrap over whole LLM x task clusters)."""
        cells = self.read(self.source)
        chosen = cells[(cells["estimator"] == self.selection.estimator) & (cells["evaluation"] == self.evaluation)]
        rows = {}
        for rung, _label in self.groups[2][1][:4]:
            part = chosen[chosen["rung"] == rung].reset_index(drop=True)
            assert len(part), f"no cells for {rung}"
            ape = part["cell_ape_pct"].to_numpy(float)
            means = [ape[rows_].mean() for rows_ in ClusterBootstrap().draws(part, self.draws, np.random.default_rng(self.seed))]
            rows[rung] = {"mean": ape.mean(), "low": np.percentile(means, 5), "high": np.percentile(means, 95)}
        return pd.DataFrame.from_dict(rows, orient="index")

    def errors(self) -> pd.DataFrame:
        """Return mean, low and high of every row; our equation carries the interval of the paper's tables."""
        forms = PublishedFormsTable(self.data, self.style, self.selection).errors()
        table = pd.concat([forms, self.ladder_errors()])
        intervals = self.read(ModelErrorIntervals.source)
        own = intervals[(intervals["evaluation"] == self.evaluation) & (intervals["task"] == "all")
                        & (intervals["unit"] == ModelErrorIntervals.unit) & (intervals["score"] == "mae")].iloc[0]
        assert abs(own["value"] - table.loc[self.selection.final_rung, "mean"]) < 1e-6, "interval of another fit"
        table.loc[self.selection.final_rung, ["low", "high"]] = own["low"], own["high"]
        assert table["mean"].between(table["low"], table["high"]).all(), "a mean lies outside its interval"
        return table

    def write(self, output_dir: Path) -> Path:
        """One panel, one row per form; marker = mean, line = 90 % interval, blue band = our equation."""
        errors, s = self.errors(), self.style
        final = self.selection.final_rung
        fig, ax = plt.subplots(figsize=(s.column_in, 3.8))
        ours = errors.loc[final, "mean"]
        ax.axvline(ours, color=s.series[0], lw=0.7, ls=(0, (3, 2)), zorder=1)
        y = 0.0
        for heading, rows in self.groups:
            ax.text(-0.02, y, heading, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5,
                    fontweight="bold", color=s.text)
            y -= 1
            for rung, label in rows:
                # A row with several label lines is taller; its marker sits at the middle of the lines.
                extra = self.line_gap * label.count("\n")
                y -= extra / 2
                self.draw_row(ax, y, rung, errors.loc[rung], extra)
                self.draw_label(ax, y, rung, label)
                y -= 1 + extra / 2
            ax.axhline(y + 0.35, color=s.grid, lw=0.6, zorder=0) if rows is not self.groups[-1][1] else None
            y -= 0.3
        ax.set_yticks([])
        ax.set_ylim(y + 0.6, 0.6)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 130)
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.grid(axis="x", color=s.grid, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Mean cell error on a held-out task (%, log scale)", fontsize=6.5, x=0.36)
        self.legend(ax)
        s.clean(ax)
        fig.tight_layout(pad=0.3)
        return self.save(fig, output_dir)

    def row_color(self, rung: str) -> str:
        """Return blue for our equation, orange for a published form with our extension, else the text ink."""
        extended = {name for name, _label in self.groups[1][1]}
        ours = rung == self.selection.final_rung or rung.startswith("P Ours")
        return self.style.series[0] if ours else self.extension_color if rung in extended else self.style.text

    def draw_label(self, ax: plt.Axes, y: float, rung: str, label: str) -> None:
        """Write the row label; of an extended form only the lines we added carry the extension colour."""
        lines, color, final = label.split("\n"), self.row_color(rung), rung == self.selection.final_rung
        for i, line in enumerate(lines):
            published = color == self.extension_color and i == 0
            ax.text(-0.02, y + self.line_gap * ((len(lines) - 1) / 2 - i), line, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=6.5, color=self.style.text if published else color,
                    fontweight="bold" if final else "normal")

    def draw_row(self, ax: plt.Axes, y: float, rung: str, row: pd.Series, extra: float) -> None:
        """Draw the interval, the mean marker and the mean value of one form."""
        s, final = self.style, rung == self.selection.final_rung
        assert row["low"] > 0.8 and row["high"] < 130, f"{rung}: interval outside the axis"
        color = self.row_color(rung)
        if final:
            ax.axhspan(y - 0.5 - extra / 2, y + 0.5 + extra / 2, color=s.series[0], alpha=0.12, lw=0, zorder=0)
        ax.plot([row["low"], row["high"]], [y, y], color=color, lw=1.4 if final else 1.0, zorder=2, solid_capstyle="butt")
        face = "white" if rung in self.timed else color
        ax.plot([row["mean"]], [y], "o", ms=5.5 if final else 4, mfc=face, mec=color, mew=1.0, zorder=3)
        ax.annotate(f"{row['mean']:.1f}", (row["high"], y), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=6.5, color=color, fontweight="bold" if final else "normal")

    def legend(self, ax: plt.Axes) -> None:
        """Explain the markers below the axis label."""
        s = self.style
        handles = [plt.Line2D([], [], marker="o", ls="", ms=4, mfc=s.text, mec=s.text, label="without run time"),
                   plt.Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=s.text, label="with measured run time"),
                   plt.Line2D([], [], color=s.text, lw=1.0, label="90\u2009% CI")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.2, -0.12), ncol=3, fontsize=6, handletextpad=0.2,
                  columnspacing=0.9, borderpad=0)


class ModelErrorIntervals:
    """90 % bootstrap intervals of the final rung's mean cell error (``scripts/model_error_intervals.py``).

    The paper gives every model error with a confidence interval (user 2026-11-28); tables show the LLM × task
    cluster interval (conservative: cells of one LLM and task share coefficients), the text also the cell interval.
    """

    source = "energy_model/2026-11-28_model_error/model_error_intervals.csv"
    unit = "LLM x task"

    def __init__(self, table: pd.DataFrame) -> None:
        """Keep the interval table."""
        self.table = table

    def interval(self, evaluation: str, mae: float) -> str:
        """Return ``[low, high]`` of the pooled MAE of one evaluation, asserting it belongs to ``mae``."""
        row = self.table[(self.table["evaluation"] == evaluation) & (self.table["task"] == "all")
                         & (self.table["unit"] == self.unit) & (self.table["score"] == "mae")]
        assert len(row) == 1, f"no {self.unit} interval for {evaluation}"
        row = row.iloc[0]
        # The interval must come from the same cells as the table's point value.
        assert abs(row["value"] - mae) < 1e-6, f"{evaluation}: interval for {row['value']:.4f}, table shows {mae:.4f}"
        return f"[{row['low']:.1f}, {row['high']:.1f}]"


class PublishedFormsTable(PaperTable):
    """Published energy forms refitted on our windows: error on a held-out task, as published and extended by us.

    Main check and measure of the comparison (decisions register 2026-11-30): mean cell error, held-out task, B0.
    """

    name = "tab_forms"
    forms_source = "energy_model/2026-11-30_published_forms/form_errors.csv"
    time_source = "energy_model/2026-11-30_published_forms/time_prediction.csv"
    evaluation = "held-out task"
    # (rung, label, run time the form reads); the constant of a form is named in the caption.
    published = (("B Wilkins + c0", "Token-product", "no"), ("B Vellaisamy + c0", "Decode-step, per token", "no"),
                 ("P Vellaisamy step + c0", "Decode-step, per step", "no"),
                 ("P Vellaisamy step (measured steps)", "Decode-step, measured steps", "no"),
                 ("P Niu", "Work-time", "measured"), ("P Luo", "Step-sharing", "no"))
    extended = (("P Niu + prompt", "Work-time, computed prompt", "measured"),
                ("P Niu + prompt (time predicted)", "Work-time, computed prompt", "predicted"),
                ("P Luo + prefix cache", "Step-sharing, prefix cache", "no"))

    def errors(self) -> pd.DataFrame:
        """Return mean error and interval per form on the held-out task (ours with the paper's interval)."""
        forms = self.read(self.forms_source)
        forms = forms[(forms["estimator"] == self.selection.estimator) & (forms["evaluation"] == self.evaluation)]
        forms = forms.set_index("rung")[["mean", "low", "high"]]
        time = self.read(self.time_source)
        time = time[time["evaluation"] == f"B0 {self.evaluation}"].set_index("rung")
        time = time[["mean", "mean_low", "mean_high"]].set_axis(["mean", "low", "high"], axis=1)
        table = pd.concat([forms, time])
        wanted = [name for name, _, _ in (*self.published, *self.extended)] + [self.selection.final_rung, "P Ours + time + c0"]
        assert set(wanted) <= set(table.index), "a form is missing"
        return table.loc[wanted]

    def write(self, output_dir: Path) -> Path:
        """Rows = form (published, extended, ours); run time read, mean cell error and 90 % interval."""
        errors = self.errors()
        ours = self.read(ModelErrorIntervals.source)
        mae = errors.loc[self.selection.final_rung, "mean"]
        own = ModelErrorIntervals(ours).interval(self.evaluation, mae)
        lines = [r"\begin{tabular}{@{}llr@{\ }l@{}}", r"\toprule", r"Form & Run time & Error (\%) & 90\,\% CI \\", r"\midrule",
                 r"\multicolumn{4}{l}{\emph{As published}} \\"]
        lines += [self.row(errors, *form) for form in self.published]
        lines += [r"\midrule", r"\multicolumn{4}{l}{\emph{Extended to our setting}} \\"]
        lines += [self.row(errors, *form) for form in self.extended]
        lines += [r"\midrule", rf"Ours, Eq.~\eqref{{eq:l4ca}} & no & {mae:.1f} & {own} \\",
                  self.row(errors, "P Ours + time + c0", "Ours with run time", "measured"), r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)

    @staticmethod
    def row(errors: pd.DataFrame, rung: str, label: str, time: str) -> str:
        """Return one LaTeX row."""
        e = errors.loc[rung]
        return rf"{label} & {time} & {e['mean']:.1f} & [{e['low']:.1f}, {e['high']:.1f}] \\"


class Rq1Table(PaperTable):
    """Per task: mean / max cell error of the final rung and of the two literature forms, both evaluations."""

    name = "tab_rq1"
    with_intervals = True
    @property
    def forms(self) -> tuple[tuple[str, str], ...]:
        """The two literature forms and the config's final rung, with column labels."""
        return (("B Wilkins + c0", "Token-product"), ("B Vellaisamy + c0", "Decode-step, per token"), (self.selection.final_rung, "Ours"))

    def write(self, output_dir: Path) -> Path:
        """Rows = task; per evaluation the mean (max) cell APE of each form, pooled over the four LLMs."""
        cells = self.read(Rq1Ladder.source)
        cells = cells[(cells["estimator"] == self.selection.estimator) & cells["rung"].isin(dict(self.forms))]
        intervals = ModelErrorIntervals(self.read(ModelErrorIntervals.source)) if self.with_intervals else None
        lines = [r"\begin{tabular}{l rrr rrr}", r"\toprule",
                 r" & \multicolumn{3}{c}{Held-out cells} & \multicolumn{3}{c}{Held-out task} \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                 "Task & " + " & ".join(label for _, label in self.forms * 2) + r" \\", r"\midrule"]
        for task, label in [*TASK.items(), ("all", "All")]:
            part = cells if task == "all" else cells[cells["task"] == task]
            values = []
            for evaluation in ("held-out cells", "held-out task"):
                for rung, _ in self.forms:
                    ape = part[(part["evaluation"] == evaluation) & (part["rung"] == rung)]["cell_ape_pct"]
                    assert len(ape), f"no cells for {task} {evaluation} {rung}"
                    # The pooled error of our equation carries its LLM x task interval (mandatory, 2026-11-28).
                    ours_all = intervals is not None and task == "all" and rung == self.selection.final_rung
                    ci = f" {intervals.interval(evaluation, ape.mean())}" if ours_all else ""
                    values.append(f"{ape.mean():.1f}{ci} ({ape.max():.0f})")
            rule = r"\midrule" + "\n" if task == "all" else ""
            lines.append(f"{rule}{label} & " + " & ".join(values) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)


class PredictiveTable(PaperTable):
    """Explanation (measured inputs) vs prediction before the run (pilot + KV pool) of the final rung.

    Predicted numbers are means over the pilot draws with the range of the mean (decisions register 2026-11-28).
    """

    name = "tab_predictive"
    with_intervals = True
    ie_source = "energy_model/2026-11-28_predictive/predictive_scores.csv"
    ie_draws = "energy_model/2026-11-28_predictive/predictive_draw_summary.csv"
    ie_draw_intervals = "energy_model/2026-11-28_predictive/predictive_draw_intervals.csv"
    bfcl_intervals = "energy_model/2026-11-28_model_error/bfcl_error_intervals.csv"
    bfcl_measured = "energy_model/2026-11-28_bfcl_intervals/transfer_summary.csv"
    bfcl_draws = "energy_model/2026-11-28_bfcl_predictive/predictive_transfer_draw_summary.csv"
    explained = "measured (descriptive)"
    predicted = ("cache share from pilot + N_out from pilot + preemptions from KV overload + "
                 "B̄ from KV capacity, calibrated")
    evaluations = (("held-out serving cell", "New serving setting"), ("held-out task", "New task"))

    def explained_cell(self, scores: pd.DataFrame, evaluation: str) -> str:
        """Mean [LLM x task interval] (median, max) cell error of the equation with measured inputs."""
        if not self.with_intervals:
            return self.ie_cell(scores, evaluation, self.explained)
        row = scores[(scores["evaluation"] == evaluation) & (scores["scenario"] == self.explained)]
        assert len(row) == 1, f"no score for {evaluation} / {self.explained}"
        row = row.iloc[0]
        ci = ModelErrorIntervals(self.read(ModelErrorIntervals.source)).interval(evaluation, row["mean_cell_ape"])
        return f"{row['mean_cell_ape']:.1f} {ci} ({row['median_cell_ape']:.1f}, {row['max_cell_ape']:.0f})"

    def ie_cell(self, scores: pd.DataFrame, evaluation: str, scenario: str) -> str:
        """Mean (median, max) cell error of one scenario on one evaluation."""
        row = scores[(scores["evaluation"] == evaluation) & (scores["scenario"] == scenario)]
        assert len(row) == 1, f"no score for {evaluation} / {scenario}"
        row = row.iloc[0]
        # Pilot runs without a measured share (pre-fix MasakhaNER) fall back to the template share: keep it rare.
        assert row["fallback_share"] < 0.05 or scenario == self.explained, f"{scenario}: fallback on {evaluation}"
        return f"{row['mean_cell_ape']:.1f} ({row['median_cell_ape']:.1f}, {row['max_cell_ape']:.0f})"

    def ie_draw_cell(self, draws: pd.DataFrame, evaluation: str, scenario: str) -> str:
        """Mean over pilot draws of the mean [LLM x task interval] (median, max) cell error, and the range over draws."""
        row = draws[(draws["evaluation"] == evaluation) & (draws["scenario"] == scenario)]
        assert len(row) == 1 and row["n_draws"].iloc[0] >= 2, f"no draw summary for {evaluation} / {scenario}"
        row = row.iloc[0]
        spread = (f"({row['median_cell_ape_mean']:.1f}, {row['max_cell_ape_mean']:.0f}); "
                  f"draws {row['mean_cell_ape_min']:.1f}--{row['mean_cell_ape_max']:.1f}")
        if not self.with_intervals:
            return f"{row['mean_cell_ape_mean']:.1f} {spread}"
        bounds = self.read(self.ie_draw_intervals)
        ci = bounds[(bounds["evaluation"] == evaluation) & (bounds["scenario"] == scenario)
                    & (bounds["unit"] == ModelErrorIntervals.unit)]
        assert len(ci) == 1, f"no draw-mean interval for {evaluation} / {scenario}"
        ci = ci.iloc[0]
        # The interval belongs to the draw mean shown (cell errors averaged over the same draws).
        assert abs(ci["mean_cell_ape"] - row["mean_cell_ape_mean"]) < 1e-6, f"{evaluation}: interval of another mean"
        return f"{row['mean_cell_ape_mean']:.1f} [{ci['low']:.1f}, {ci['high']:.1f}] {spread}"

    def bfcl_upper(self, inputs: str, medians: pd.Series) -> str:
        """Return the largest upper interval bound over LLMs of the median cell error, checked against ``medians``."""
        if not self.with_intervals:
            return ""
        bounds = self.read(self.bfcl_intervals)
        bounds = bounds[bounds["inputs"] == inputs].set_index("model")
        assert set(bounds.index) == set(medians.index), f"{self.bfcl_intervals}: LLMs differ for {inputs}"
        # The intervals must belong to the medians the table shows.
        assert np.allclose(bounds.loc[medians.index, "median"], medians), f"{inputs}: intervals of other medians"
        return f"CI $\\le${bounds['high'].max():.0f}; max "

    def bfcl_draw_cell(self) -> str:
        """Range over LLMs of the mean over pilot draws of the median (max) cell error."""
        table = self.read(self.bfcl_draws)
        table = table[(table["rung"] == self.selection.final_rung) & (table["source"] == "IE B0")]
        assert len(table) == len(LLM) and (table["n_draws"] >= 2).all(), f"{self.bfcl_draws}: one row per LLM expected"
        upper = self.bfcl_upper("before the run", table.set_index("model")["median_pct_mean"])
        return (f"{table['median_pct_mean'].min():.1f}--{table['median_pct_mean'].max():.1f} "
                f"({upper}$\\le${table['max_pct_mean'].max():.0f})")

    def bfcl_cell(self, source: str) -> str:
        """Range over LLMs of the median (max) cell error of the final rung fitted on B0."""
        table = self.read(source)
        table = table[(table["rung"] == self.selection.final_rung) & (table["source"] == "IE B0")]
        assert len(table) == len(LLM), f"{source}: one row per LLM expected"
        upper = self.bfcl_upper("measured", table.set_index("model")["median_pct"])
        return (f"{table['median_pct'].min():.1f}--{table['median_pct'].max():.1f} "
                f"({upper}$\\le${table['max_pct'].max():.0f})")

    def write(self, output_dir: Path) -> Path:
        """Rows = what is predicted; columns = measured vs estimated inputs."""
        scores, draws = self.read(self.ie_source), self.read(self.ie_draws)
        # The main draw must not fall back to the template share (checked on the per-draw scores of seed 0).
        self.ie_cell(scores, self.evaluations[0][0], self.predicted)
        lines = [r"\begin{tabular}{l rr}", r"\toprule",
                 f" & Measured inputs & Before the run ({int(draws['n_draws'].min())} pilot draws) \\\\",
                 r"\midrule"]
        for evaluation, label in self.evaluations:
            ci_label = "[90\\,\\% CI] " if self.with_intervals else ""
            lines.append(f"{label}, mean {ci_label}(median, max) \\% & {self.explained_cell(scores, evaluation)} & "
                         f"{self.ie_draw_cell(draws, evaluation, self.predicted)} \\\\")
        bfcl_label = "(upper 90\\,\\% CI; max)" if self.with_intervals else "(max)"
        lines.append(f"BFCL, median per LLM {bfcl_label} \\% & {self.bfcl_cell(self.bfcl_measured)} & "
                     f"{self.bfcl_draw_cell()} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)


class Rq1TablePoint(Rq1Table):
    """``tab_rq1`` without intervals (point values only), kept beside the interval version (user 2026-11-28)."""

    name = "tab_rq1_point"
    with_intervals = False


class PredictiveTablePoint(PredictiveTable):
    """``tab_predictive`` without intervals (point values and draw ranges), kept beside the interval version."""

    name = "tab_predictive_point"
    with_intervals = False


class Rq1PredictiveByLlm(PaperFigure):
    """Mean cell error with inputs measured in the run vs inputs estimated before it, per LLM (replaced in the paper by
    ``Rq1Predictive``, the operator situations, on 2026-12-03; kept for the per-LLM view).

    Four panels with the same rows. IE: new serving setting and new task, per LLM and over all LLMs (only the latter has
    an interval: LLM x task clusters; one LLM has four task clusters, too few). BFCL: per calling protocol, equation
    fitted on the IE tasks, interval over serving cells (average: resampled within each LLM). Before the run: errors averaged over the pilot draws.
    """

    name = "rq1_predictive_by_llm"
    ie_source = "energy_model/2026-12-01_predictive_cells/predictive_draw_cells.csv"
    bfcl_source = "energy_model/2026-12-01_bfcl_protocol/bfcl_protocol_error_intervals.csv"
    panels = (("IE: new serving setting", "held-out serving cell"), ("IE: new task", "held-out task"),
              ("BFCL: pycall", "pycall"), ("BFCL: fc", "fc"))
    inputs = ("measured", "before the run")
    offset, limit = 0.2, 18.0
    pooled, pooled_key = "Average", "average"

    @property
    def rows(self) -> tuple[str, ...]:
        """Row labels of every panel, top to bottom."""
        return (*LLM.values(), self.pooled)

    def ie_errors(self, evaluation: str) -> dict[tuple[str, str], tuple[float, ...]]:
        """Return (mean,) per LLM and (mean, low, high) over all LLMs, per inputs, of one IE evaluation."""
        cells, bounds = self.read(self.ie_source), self.read(PredictiveTable.ie_draw_intervals)
        own = self.read(ModelErrorIntervals.source)
        own = own[(own["evaluation"] == evaluation) & (own["task"] == "all") & (own["unit"] == ModelErrorIntervals.unit)
                  & (own["score"] == "mae")]
        bounds = bounds[(bounds["evaluation"] == evaluation) & (bounds["scenario"] == PredictiveTable.predicted)
                        & (bounds["unit"] == ModelErrorIntervals.unit)]
        pooled = {self.inputs[0]: own[["value", "low", "high"]], self.inputs[1]: bounds[["mean_cell_ape", "low", "high"]]}
        scenarios = dict(zip(self.inputs, (PredictiveTable.explained, PredictiveTable.predicted), strict=True))
        errors: dict[tuple[str, str], tuple[float, ...]] = {}
        for inputs, scenario in scenarios.items():
            part = cells[(cells["evaluation"] == evaluation) & (cells["scenario"] == scenario)]
            assert len(pooled[inputs]) == 1, f"one pooled interval expected: {evaluation}, {inputs}"
            total = tuple(pooled[inputs].iloc[0])
            # The per-LLM cells must be the cells of the published pooled number.
            assert abs(part["cell_ape_pct"].mean() - total[0]) < 1e-6, f"{evaluation}, {inputs}: cells of another run"
            errors |= {(LLM[m], inputs): (value,) for m, value in part.groupby("model")["cell_ape_pct"].mean().items()}
            errors[self.pooled, inputs] = total
        return errors

    def bfcl_errors(self, protocol: str) -> dict[tuple[str, str], tuple[float, ...]]:
        """Return (mean, low, high) per LLM and inputs of one calling protocol."""
        table = self.read(self.bfcl_source)
        table = table[(table["protocol"] == protocol) & (table["score"] == "mean")].set_index(["model", "inputs"])
        assert table.index.is_unique and len(table), f"rows of {protocol}"
        names = LLM | {self.pooled_key: self.pooled}
        return {(names[m], i): tuple(row[["value", "low", "high"]]) for (m, i), row in table.iterrows()}

    def write(self, output_dir: Path) -> Path:
        """Two by two panels, two markers per row."""
        s = self.style
        fig, axes = plt.subplots(2, 2, figsize=(s.column_in, 3.6))
        for index, (ax, (title, key)) in enumerate(zip(axes.flat, self.panels, strict=True)):
            errors = self.ie_errors(key) if index < 2 else self.bfcl_errors(key)
            rows = self.rows
            assert_within([v for values in errors.values() for v in values], 0.0, self.limit, f"{self.name} {title}")
            # The average stands apart from the LLMs it summarises.
            ax.axhspan(-len(rows) + 0.5, -len(rows) + 1.5, color=s.grid, alpha=0.55, lw=0, zorder=0)
            for position, label in enumerate(rows):
                self.draw_row(ax, -position, label, errors)
            ax.set_yticks([-p for p in range(len(rows))], rows if index % 2 == 0 else [""] * len(rows), fontsize=6.5)
            ax.get_yticklabels()[-1].set_fontweight("bold")
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-len(rows) + 0.5, 0.5)
            ax.set_xlim(0, self.limit)
            ax.set_xticks([0, 5, 10, 15])
            ax.set_title(title, fontsize=6.5, fontweight="bold", color=s.text, pad=3)
            ax.grid(axis="x", color=s.grid, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            s.clean(ax)
        fig.supxlabel("Mean cell error (%)", fontsize=6.5, color=s.text, y=0.075)
        self.legend(fig)
        fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.8, rect=(0, 0.085, 1, 1))
        return self.save(fig, output_dir)

    def draw_row(self, ax: plt.Axes, y: float, label: str, errors: dict[tuple[str, str], tuple[float, ...]]) -> None:
        """Draw both inputs of one row (interval if there is one, marker, value), or name a missing combination."""
        if (label, self.inputs[0]) not in errors:
            ax.text(0.4, y, "not measured", va="center", fontsize=6, color=self.style.muted)
            return
        color = dict(zip(self.rows, (*LLM_COLOR.values(), self.style.text), strict=True))[label]
        for sign, marker, inputs in zip((1, -1), "oD", self.inputs, strict=True):
            value, *bounds = errors[label, inputs]
            level = y + sign * self.offset
            ax.plot(bounds, [level] * len(bounds), color=color, lw=1.0, zorder=2, solid_capstyle="butt")
            ax.plot([value], [level], marker, ms=4 if marker == "o" else 3.2, color=color, zorder=3)
            ax.annotate(f"{value:.1f}", (max([value, *bounds]), level), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=6, color=self.style.text, fontweight="bold" if label == self.pooled else "normal")

    def legend(self, fig: plt.Figure) -> None:
        """Explain the markers below the panels."""
        s = self.style
        handles = [plt.Line2D([], [], marker=m, ls="", ms=4 if m == "o" else 3.2, color=s.text, label=label)
                   for m, label in (("o", "measured inputs"), ("D", "inputs estimated before the run"))]
        handles.append(plt.Line2D([], [], color=s.text, lw=1.0, label="90\u2009% CI"))
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6, handletextpad=0.3, columnspacing=0.9, borderpad=0.1)


@dataclass(frozen=True)
class ScenarioRow:
    """One row of the situations figure: label, standard actions, and the summary rows of its two markers."""

    label: str
    actions: str
    source: str
    evaluation: str
    scenario: str  # prefix of the scenario label (combined scenarios carry the estimates after " + ")
    template_scenario: str | None = None  # the open marker: cache share from the prompt template
    partial: bool = False  # the measured runs are parts of jobs (2-3 languages), drawn in their own colour


class Rq1Predictive(PaperFigure):
    """Error of the prediction before the run, by what the operator has (docs/handoff/ics2027_prediction_scenarios.md).

    Rows = situations with their standard actions (S: vLLM start without requests, P: 50-request pilot, M: measured run
    of a part of the job); filled marker = cache share from the pilot (or an earlier run), open marker = from the prompt
    template. All on the plain-JSON cells, mean cell error with its 90 % LLM x task cluster interval; the first row is the
    error after the run (inputs measured) for reference. A pilot alone (no measured run of a new LLM, 45 %) is given in
    the text, not drawn.
    """

    name = "rq1_predictive"
    short = "energy_model/2026-12-03_short_pilot_share/short_pilot_comparison.csv"
    few = "energy_model/2026-12-03_few_runs/few_runs_summary.csv"
    partial = "energy_model/2026-12-03_few_runs_partial_pilot/few_runs_summary.csv"
    other_partial = "energy_model/2026-12-03_few_runs_other_partial/few_runs_summary.csv"
    limit = 25.0
    known = "Known LLM, new task (P + S)"

    def rows(self) -> tuple[ScenarioRow | str, ...]:
        """Rows top to bottom; a string is a group heading."""
        earlier = "pilot, corrected cache share"
        return (
            ScenarioRow("Explanation after the run", "reference", self.short, "held-out serving cell", "measured"),
            ScenarioRow("New serving setting", "S", self.short, "held-out serving cell", "cache share from pilot"),
            "New task, new or known LLM (2M + P + S)",
            ScenarioRow("2 full runs", "", self.partial, "own task, 2 settings x 1 rep", earlier),
            ScenarioRow("2 partial runs", "", self.partial, "own task, 2 settings, 3 languages",
                        earlier, partial=True),
            self.known,
            ScenarioRow("all 126\u2013189 earlier full runs", "", self.few, "other tasks, all runs", earlier,
                        "pilot, template cache share"),
            *(row for k in (10, 5) for row in (
                ScenarioRow(f"{k} earlier full runs", "", self.few, f"other tasks, {k} runs", earlier,
                            "pilot, template cache share"),
                ScenarioRow(f"{k} earlier partial runs", "", self.other_partial, f"other tasks, {k} partial runs",
                            earlier, "pilot, template cache share", partial=True))),
        )

    def value(self, source: str, evaluation: str, scenario: str) -> tuple[float, float, float]:
        """Return mean, low and high of one summary row (asserted unique)."""
        table = self.read(source)
        part = table[(table["evaluation"] == evaluation) & table["scenario"].str.startswith(scenario)]
        assert len(part) == 1, f"one row expected: {source} {evaluation} {scenario}, got {len(part)}"
        row = part.iloc[0]
        return float(row["mean_cell_ape"]), float(row["low"]), float(row["high"])

    def write(self, output_dir: Path) -> Path:
        """One panel: a row per situation, filled and open markers with intervals and values."""
        s, rows = self.style, self.rows()
        fig, ax = plt.subplots(figsize=(s.column_in, 3.8))
        labels = []
        for position, row in enumerate(rows):
            y = -position
            if isinstance(row, str):
                labels.append(row)
                continue
            labels.append(f"{row.label}  ({row.actions})" if row.actions else f"    {row.label}")
            color = s.muted if position == 0 else (s.series[1] if row.partial else s.series[0])
            markers = [(self.value(row.source, row.evaluation, row.scenario), "o", color)]
            if row.template_scenario:
                markers.append((self.value(row.source, row.evaluation, row.template_scenario), "D", "white"))
            for (value, low, high), marker, face in markers:
                assert_within([low, high], 0.0, self.limit, f"{self.name} {row.label}")
                offset = 0.0 if len(markers) == 1 else (0.17 if marker == "o" else -0.17)
                ax.plot([low, high], [y + offset] * 2, color=color, lw=1.0, zorder=2, solid_capstyle="butt")
                ax.plot([value], [y + offset], marker, ms=4 if marker == "o" else 3.4, mfc=face, mec=color, mew=0.9,
                        zorder=3)
                ax.annotate(f"{value:.1f}", (high, y + offset), xytext=(3, 0), textcoords="offset points", va="center",
                            fontsize=5.8, color=s.text)
        ax.set_yticks([-p for p in range(len(rows))], labels, fontsize=5.6)
        for tick, row in zip(ax.get_yticklabels(), rows, strict=True):
            if isinstance(row, str):
                tick.set_fontweight("bold")
        ax.axhline(-0.5, color=s.grid, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-len(rows) + 0.5, 0.5)
        ax.set_xlim(0, self.limit)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Mean cell error (%)", fontsize=6.5)
        ax.grid(axis="x", color=s.grid, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        s.clean(ax)
        # Three columns, filled column by column: run kind | cache-share source | interval.
        handles = [plt.Line2D([], [], color=s.series[0], lw=2.0, label="full runs"),
                   plt.Line2D([], [], color=s.series[1], lw=2.0, label="partial runs"),
                   plt.Line2D([], [], marker="o", ls="", ms=4, color=s.text, label="cache share from the pilot"),
                   plt.Line2D([], [], marker="D", ls="", ms=3.4, mfc="white", mec=s.text, mew=0.9,
                              label="from the prompt template"),
                   plt.Line2D([], [], color=s.text, lw=1.0, label="90\u2009% CI")]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6, handletextpad=0.3, columnspacing=1.0,
                   borderpad=0.1)
        fig.tight_layout(pad=0.3, rect=(0, 0.09, 1, 1))
        return self.save(fig, output_dir)


# ---------------------------------------------------------------- RQ2


class PrefillShareTable(PaperTable):
    """Where the energy of IE goes: tokens per request and the prefill share of the predicted GPU energy per task.

    Shares: the computed-prompt term of the final equation (recomputation included) over the summed predicted energy,
    pooled over the LLMs, with the range over LLMs (``scripts/term_shares.py``). Tokens per request: mean over the LLMs
    (``bfcl_transfer.py`` token profile; IE plain JSON, BFCL per protocol).
    """

    name = "tab_prefill_share"
    shares_source = "energy_model/2026-12-02_term_shares/term_shares.csv"
    per_llm_source = "energy_model/2026-12-02_term_shares/term_shares_per_llm.csv"
    tokens_source = "energy_model/2026-11-28_bfcl_intervals/token_profile.csv"
    rows = (("ee", "EE"), ("masakha", "MasakhaNER"), ("ner", "NER"), ("re", "RE"),
            ("pycall", "BFCL pycall"), ("fc", "BFCL fc"))

    def write(self, output_dir: Path) -> Path:
        """Rows = tasks; columns = prompt, computed prompt and output tokens per request, prefill share with range."""
        pooled = self.read(self.shares_source).set_index("group")
        per_llm = self.read(self.per_llm_source)
        tokens = self.read(self.tokens_source).groupby("task")[
            ["prompt_per_request", "computed_prompt_per_request", "output_per_request"]].mean()
        lines = [r"\begin{tabular}{@{}l rrr rl@{}}", r"\toprule",
                 r" & \multicolumn{3}{c}{Tokens per request} & \multicolumn{2}{c}{Prefill share (\%)} \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
                 r"Task & Prompt & Computed & Output & All & LLMs \\", r"\midrule"]
        for key, label in self.rows:
            share = per_llm[per_llm["group"] == key]["prefill_pct"]
            assert len(share) >= 3 and key in tokens.index, f"{key}: missing shares or tokens"
            t = tokens.loc[key]
            lines.append(f"{label} & {t['prompt_per_request']:.0f} & {t['computed_prompt_per_request']:.0f} & "
                         f"{t['output_per_request']:.0f} & {pooled.loc[key, 'prefill_pct']:.0f} & "
                         f"{share.min():.0f}--{share.max():.0f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)


class Rq1PrefillShare(PaperFigure):
    """Where the energy of IE goes, as in the status talk: prefill and decode share per task next to the literature.

    Our rows: the bar is the average of two estimates of the prefill share, the line spans them (as on the slide):
    (1) the computed-prompt term of the final equation over the predicted energy, pooled over the LLMs
    (``scripts/term_shares.py``); (2) the maintainer's step regression (energy of each engine step on its prefill and
    decode tokens; ``origin/dev/quantization`` ``results/artifacts/rq_output_format/phase_shares.tsv``, mean over the
    three LLMs on one GPU; Llama on two GPUs is marked invalid there). BFCL has only estimate (1). Literature rows (lighter
    bars): the bar is the middle of the reported range, the line spans it; numbers are typed in from the cited pages.
    """

    name = "rq1_prefill_share"
    phase_source = "energy_model/2026-12-02_term_shares/phase_shares_maintainer.tsv"
    valid_phase_models = ("gemma-4-E4B-it", "gemma-4-12B-it", "qwen-3.5-35B-A3B")
    prefill_color, decode_color = "#d2541b", "#257de0"
    ours = (("ee", "EE"), ("pycall", "BFCL pycall"), ("masakha", "MasakhaNER"), ("ner", "NER"), ("fc", "BFCL fc"),
            ("re", "RE"))
    # (label, prefill share low, high [%], tokens in / out). ML.ENERGY Table 4 (chung2025mlenergy, p. 25): prefill =
    # 100 - decode share over Llama 3.1 8B (three PD configurations) and 70B; Solovyeva & Castor Table 2
    # (solovyeva2026decoding, arXiv 2602.05712, HF transformers on one A10, not vLLM).
    serving_literature = (("Long input", 32.8, 50.0, "4096 / 512"),
                          ("Equal lengths", 22.8, 35.2, "512 / 512"),
                          ("Long output", 1.1, 10.8, "512 / 4096"))
    single_literature = (("Code reading", 64.9, 84.4, "4-8k / \u226410"),
                         ("Code generation", 0.1, 3.4, "<1.2k / 300"))

    def ours_rows(self) -> list[tuple[str, float, float, str]]:
        """Return (label, low, high, tokens) of our tasks: the two estimates, or the equation alone on BFCL."""
        pooled = self.read(PrefillShareTable.shares_source).set_index("group")["prefill_pct"]
        tokens = self.read(PrefillShareTable.tokens_source).groupby("task")[
            ["computed_prompt_per_request", "output_per_request"]].mean()
        phase = pd.read_csv(self.data / self.phase_source, sep="\t")
        phase = phase[(phase["quantization"] == "none") & (phase["target"] == "energy")
                      & phase["model"].isin(self.valid_phase_models)]
        assert len(phase) == len(self.valid_phase_models) * len(TASK), "one phase share per IE task and LLM expected"
        second = 100 * phase.groupby("task")["prefill"].mean()
        rows = []
        for key, label in self.ours:
            values = [pooled.loc[key], *([second.loc[key]] if key in second.index else [])]
            t = tokens.loc[key]
            rows.append((label, min(values), max(values),
                         f"{t['computed_prompt_per_request']:.0f} / {t['output_per_request']:.0f}"))
        return rows

    def write(self, output_dir: Path) -> Path:
        """Three panels (ours, vLLM-based benchmark, no serving engine) of stacked 100 % bars with token counts."""
        s = self.style
        groups = (("This work: IE and function calling (vLLM)", self.ours_rows(), 1.0),
                  ("Literature (a): ML.ENERGY, synthetic requests (vLLM)", list(self.serving_literature), 0.45),
                  ("Literature (b): code tasks (Hugging Face Transformers)", list(self.single_literature), 0.45))
        fig, axes = plt.subplots(3, 1, figsize=(s.column_in, 3.9), sharex=True,
                                 gridspec_kw={"height_ratios": [len(g[1]) for g in groups], "hspace": 0.7})
        for ax, (_heading, rows, alpha) in zip(axes, groups, strict=True):
            for y, (_label, low, high, tokens) in enumerate(rows):
                self.draw_row(ax, y, low, high, tokens, alpha, ours=ax is axes[0])
            ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.2)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            # The axis ends at 100 %; the room to its right holds the token counts.
            ax.set_xlim(0, 136)
            ax.axvline(50, color=s.muted, lw=0.5, ls=(0, (2, 2)), zorder=0)
            s.clean(ax)
            ax.spines["bottom"].set_bounds(0, 100)
        axes[-1].set_xticks([0, 25, 50, 75, 100])
        axes[-1].set_xlabel("Share of GPU energy (%)", fontsize=6.5, x=0.37)
        # Two legend rows: the colours, then the meaning of the range line.
        colours = [plt.Rectangle((0, 0), 1, 1, color=self.prefill_color, label="prefill (prompt)"),
                   plt.Rectangle((0, 0), 1, 1, color=self.decode_color, label="decode (output)")]
        line = [plt.Line2D([], [], color=s.text, lw=1.0, marker="|", ms=4,
                           label="range: our two estimates; literature: over models and setups")]
        for handles, y in ((colours, 0.035), (line, 0.0)):
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, y), ncol=2, fontsize=6,
                       handletextpad=0.3, columnspacing=0.9, borderpad=0.1, frameon=False)
        fig.subplots_adjust(left=0.25, right=0.98, top=0.93, bottom=0.17)
        # Panel headings start at the left edge of the figure, above each panel, so they never cross the bars.
        for ax, (heading, _rows, _alpha) in zip(axes, groups, strict=True):
            top = ax.get_position().y1
            fig.text(0.01, top + 0.012, heading, ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=s.text)
        right = axes[0].get_position()
        fig.text(right.x0 + right.width * 102 / 136, right.y1 + 0.012, "tokens in / out", ha="left", va="bottom",
                 fontsize=5.5, color=s.muted)
        return self.save(fig, output_dir)

    def draw_row(self, ax: plt.Axes, y: float, low: float, high: float, tokens: str, alpha: float, ours: bool) -> None:
        """One stacked bar at the middle of its range, the range line, the share label and the token counts."""
        s, share = self.style, (low + high) / 2
        for left, width, color in ((0, share, self.prefill_color), (share, 100 - share, self.decode_color)):
            ax.barh(y, width, left=left, color=color, alpha=alpha, height=0.62, lw=0)
        if high - low > 0.5:
            ax.plot([low, high], [y, y], color=s.text, lw=1.0, marker="|", ms=4, zorder=3)
        text = f"{share:.0f}\u2009%" if ours or high - low < 4 else f"{low:.0f}\u2013{high:.0f}\u2009%"
        # Our shares sit inside the bar; a published range is written beside its line, left of it near 100 %.
        inside = ours and share > 18
        left_of_line = not ours and high > 75
        x, align = (2, "left") if inside else (low - 2, "right") if left_of_line else (high + 2, "left")
        ax.text(x, y, text, va="center", ha=align, fontsize=5.8, color="white" if inside else s.text,
                fontweight="bold",
                bbox=None if ours else {"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.85})
        ax.text(102, y, tokens, va="center", ha="left", fontsize=5.5, color=s.text)

class TwoWaysTable(PaperTable):
    """Example runs: a change lowers or raises energy by shortening the run (static) or the work (dynamic).

    Formats and grammar: ``format_static_dynamic.py`` (run means, % of plain JSON). Serving: ``max_num_seqs`` 256 vs
    512 at 16,384 batched tokens, plain JSON, strata of identical requests (``mechanism.py``); static includes the
    small change of idle power between the runs.
    """

    name = "tab_two_ways"
    formats_source = "energy_model/2026-11-30_static_dynamic/static_dynamic.csv"
    serving_source = "energy_model/2026-11-14_ladder2/mechanism_serving.csv"
    format_rows = (("Fewer output tokens", "DST", "gemma-4-12B-it", "ner", "dst/none"),
                   ("More output tokens", "DST", "qwen-3.5-35B-A3B", "re", "dst/none"),
                   ("Same work, longer run", "Grammar", "gemma-4-E4B-it", "ner", "json/xgrammar"))
    serving_rows = (("Fewer requests per step", "gemma-4-E4B-it", "ner"),
                    ("Fewer requests per step", "llama-3-3-70B-it", "ner"),
                    ("Fewer preemptions", "gemma-4-12B-it", "re"))
    serving_level = "256/16384"

    def format_line(self, table: pd.DataFrame, _effect: str, lever: str, model: str, task: str, arm: str) -> str:
        """One table line of a format or grammar comparison."""
        row = table[(table["model"] == model) & (table["task"] == task) & (table["arm"] == arm)]
        assert len(row) == 1, f"one row expected: {model} {task} {arm}"
        r = row.iloc[0]
        assert abs(r["static_points"] + r["dynamic_points"] - r["energy_pct"]) < 1e-6, "parts do not add up"
        return self.line(lever, model, task, r["output_tokens_pct"], r["time_pct"], r["energy_pct"],
                         r["static_points"], r["dynamic_points"])

    def serving_line(self, table: pd.DataFrame, _effect: str, model: str, task: str) -> str:
        """One table line of the serving comparison (output tokens are those of the same requests)."""
        row = table[(table["model"] == model) & (table["task"] == task) & (table["file_type"] == "json")
                    & (table["decoding"] == "none") & (table["level"] == self.serving_level)]
        assert len(row) == 1, f"one row expected: {model} {task}"
        r = row.iloc[0]
        static = r["static_time_pct"] + r["static_idle_pct"]
        assert abs(static + r["dynamic_pct"] - r["d_energy_pct"]) < 1e-6, "parts do not add up"
        return self.line("256 seqs", model, task, None, 100 * (r["time_s"] / r["time_s_ref"] - 1),
                         r["d_energy_pct"], static, r["dynamic_pct"])

    @staticmethod
    def line(lever: str, model: str, task: str, tokens: float | None, *values: float) -> str:
        """Format the cells of one line."""
        cells = ["--" if tokens is None else signed(tokens, 0), *(signed(v, 1 if i else 0) for i, v in enumerate(values))]
        return f"{lever}, {llm_task(model, task)} & " + " & ".join(cells) + " \\\\"

    def write(self, output_dir: Path) -> Path:
        """Rows = example runs; columns = output tokens, run time, energy and its static and dynamic part."""
        formats, serving = self.read(self.formats_source), self.read(self.serving_source)
        lines = [r"\begin{tabular}{@{}l rrrrr@{}}", r"\toprule",
                 r"Change, LLM, task & Tok. & Time & $E$ & Stat. & Dyn. \\", r"\midrule"]
        lines += [self.format_line(formats, *row) for row in self.format_rows]
        lines += [self.serving_line(serving, *row) for row in self.serving_rows]
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)


class Rq2Tokens(PaperFigure):
    """Formats and grammar change energy through the tokens: all 32 contrasts against plain JSON.

    Left: change of output tokens vs measured energy change (90 % Welch interval). Right: change predicted by the final
    equation from the measured tokens and scheduler quantities vs measured change. Colour = LLM, marker = variant.
    """

    name = "rq2_tokens"
    markers = {"dst/none": ("o", "DST"), "json/xgrammar": ("^", "JSON + grammar")}
    limits = (-60.0, 26.0)

    def contrasts(self) -> pd.DataFrame:
        """Return the F0 (NER, MasakhaNER) and grid (EE, RE) contrasts of both variants."""
        frame = FormatsTable(self.data, self.style, self.selection).contrasts()
        assert len(frame) == 32 and set(frame["arm"]) == set(self.markers), "expected 16 LLM x task pairs x 2 variants"
        assert_within(frame[["measured_low", "measured_high", "predicted_pct", "output_tokens_pct"]].to_numpy().ravel(),
                      *self.limits, self.name)
        return frame

    def write(self, output_dir: Path) -> Path:
        """Two square panels sharing the measured-energy axis."""
        s, frame = self.style, self.contrasts()
        fig, (left, right) = plt.subplots(1, 2, figsize=(s.column_in, 2.75))
        # Every axis names its reference: each change is against plain JSON of the same LLM and task.
        for ax, column, label in ((left, "output_tokens_pct", "Output-token change\nvs JSON (%)"),
                                  (right, "predicted_pct", "Predicted energy\nchange vs JSON (%)")):
            self.panel(ax, frame, column)
            ax.set_xlabel(label, fontsize=6.2)
            ax.set_ylabel("Measured energy change\nvs JSON (%)", fontsize=6.2, labelpad=1)
        right.plot(self.limits, self.limits, color=s.muted, lw=0.6, ls=(0, (3, 2)), zorder=1)
        self.legend(fig)
        fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0.19, 1, 1))
        return self.save(fig, output_dir)

    def panel(self, ax: plt.Axes, frame: pd.DataFrame, column: str) -> None:
        """One marker per contrast with the interval of the measured change."""
        s = self.style
        for row in frame.itertuples():
            marker, _ = self.markers[row.arm]
            color = LLM_COLOR[row.model]
            ax.plot([getattr(row, column)] * 2, [row.measured_low, row.measured_high], color=color, lw=0.7, zorder=2)
            detected = row.measured_p_holm < 0.10
            ax.plot([getattr(row, column)], [row.measured_pct], marker, ms=3.6, mfc=color if detected else "white",
                    mec="white" if detected else color, mew=0.4 if detected else 0.6, zorder=3)
        ax.set_xlim(*self.limits)
        ax.set_ylim(*self.limits)
        ax.set_xticks([-60, -40, -20, 0, 20])
        ax.set_yticks([-60, -40, -20, 0, 20])
        ax.axhline(0, color=s.grid, lw=0.6, zorder=0)
        ax.axvline(0, color=s.grid, lw=0.6, zorder=0)
        s.clean(ax)
        self.direction_arrows(ax)

    def direction_arrows(self, ax: plt.Axes) -> None:
        """Mark the sign of the measured change in the two empty corners: above zero costs, below zero saves."""
        s = self.style
        for x, (start, end), text, align in ((-55, (3, 14), "more energy", "left"), (21, (-3, -14), "saving", "right")):
            ax.annotate("", xy=(x, end), xytext=(x, start),
                        arrowprops={"arrowstyle": "-|>", "color": s.muted, "lw": 0.5, "mutation_scale": 4})
            ax.text(x + (2.5 if align == "left" else -2.5), (start + end) / 2, text, ha=align, va="center",
                    fontsize=4.8, color=s.muted)

    def legend(self, fig: plt.Figure) -> None:
        """LLM colours and variant markers below the panels."""
        s = self.style
        handles = [plt.Line2D([], [], marker="s", ls="", ms=4, color=c, label=LLM[m]) for m, c in LLM_COLOR.items()]
        handles += [plt.Line2D([], [], marker=mk, ls="", ms=4, color=s.text, label=label) for mk, label in self.markers.values()]
        handles.append(plt.Line2D([], [], color=s.muted, lw=0.6, ls=(0, (3, 2)), label="equal"))
        handles += [plt.Line2D([], [], marker="o", ls="", ms=3.6, mfc=s.text, mec=s.text, label="detected"),
                    plt.Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=s.text, label="not detected")]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=5.8, handletextpad=0.2, columnspacing=0.8,
                   borderpad=0.1)


class Rq2Formats(PaperFigure):
    """F0 arms vs plain JSON per LLM x task: DST by equation term vs measured; grammar measured vs predicted."""

    name = "rq2_formats"
    contrasts_source = "energy_model/2026-11-27_f0/contrasts/f0_contrasts.csv"
    terms_source = "energy_model/2026-11-27_f0/contrasts/f0_terms.csv"
    terms = (("prefill_with_recompute", "computed prompt"), ("n_gen_tokens", "output tokens"),
             ("out_per_running", "output / running seqs"), ("kv_reads", "KV reads"))

    def inputs(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the F0 contrasts (F0 pairing only) and the term split, with the window constant asserted zero."""
        contrasts = self.read(self.contrasts_source)
        contrasts = contrasts[contrasts["pairing"] == "F0 arm vs F0 plain JSON"]
        terms = self.read(self.terms_source)
        assert terms.loc[terms["term"] == "fixed", "delta_pct_of_reference"].abs().max() < 1e-6, "constant moved"
        assert set(terms["term"]) - {"fixed"} == set(dict(self.terms)), "unexpected equation terms"
        return contrasts, terms

    def dst_panel(self, ax: plt.Axes, contrasts: pd.DataFrame, terms: pd.DataFrame, rows: list) -> None:
        """Stacked predicted term changes (negative left, positive right) and the measured change with its interval."""
        s = self.style
        for yi, (model, task) in enumerate(rows):
            split = terms[(terms["model"] == model) & (terms["task"] == task) & (terms["arm"] == "dst/none")]
            split = split.set_index("term")["delta_pct_of_reference"]
            low = high = 0.0
            for (term, label), color in zip(self.terms, s.series, strict=True):
                value = float(split[term])
                start = low if value < 0 else high
                ax.barh(yi, value, left=start, height=0.62, color=color, edgecolor="white", linewidth=0.4,
                        label=label if yi == 0 else None, zorder=2)
                low, high = (low + value, high) if value < 0 else (low, high + value)
            row = contrasts[(contrasts["model"] == model) & (contrasts["task"] == task) & (contrasts["arm"] == "dst/none")]
            assert len(row) == 1, f"{model} {task}: one DST contrast expected"
            row = row.iloc[0]
            ax.errorbar(row["measured_pct"], yi, xerr=[[row["measured_pct"] - row["measured_low"]],
                                                        [row["measured_high"] - row["measured_pct"]]],
                        fmt="o", ms=2.8, color=s.text, elinewidth=0.6, capsize=0, zorder=3,
                        label="measured (90 % CI)" if yi == 0 else None)
        ax.set_title("DST vs JSON", fontsize=6.5, color=s.text, pad=2)
        s.clean(ax, zero="x")
        # Labelled ticks every 10 points, minor ticks every 5 (user 2026-11-29: -20 / 0 alone too coarse)
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))

    def grammar_panel(self, ax: plt.Axes, contrasts: pd.DataFrame, rows: list) -> None:
        """Measured change with its interval and the token-predicted change of the grammar arm."""
        s = self.style
        for yi, (model, task) in enumerate(rows):
            row = contrasts[(contrasts["model"] == model) & (contrasts["task"] == task)
                            & (contrasts["arm"] == "json/xgrammar")]
            assert len(row) == 1, f"{model} {task}: one grammar contrast expected"
            row = row.iloc[0]
            assert -4 < row["measured_low"] and row["measured_high"] < 8, f"{model} {task}: interval outside the axis"
            ax.scatter([row["predicted_pct"]], [yi], s=10, facecolors="none", edgecolors=s.series[0], linewidths=0.7,
                       zorder=3, label="predicted from tokens" if yi == 0 else None)
            ax.errorbar(row["measured_pct"], yi, xerr=[[row["measured_pct"] - row["measured_low"]],
                                                        [row["measured_high"] - row["measured_pct"]]],
                        fmt="o", ms=2.8, color=s.text, elinewidth=0.6, capsize=0, zorder=4)
        grammar = contrasts[contrasts["arm"] == "json/xgrammar"]
        assert_within(pd.concat([grammar["measured_low"], grammar["measured_high"], grammar["predicted_pct"]]), -4, 8,
                      "grammar panel")
        ax.set_xlim(-4, 8)
        ax.set_title("Grammar vs JSON", fontsize=6.5, color=s.text, pad=2)
        s.clean(ax, zero="x")
        # Labelled ticks every 4 points, minor ticks every 1 (user 2026-11-29: 0 / 5 alone too coarse; 2 overlaps)
        ax.xaxis.set_major_locator(MultipleLocator(4))
        ax.xaxis.set_minor_locator(MultipleLocator(1))

    def write(self, output_dir: Path) -> Path:
        """Two panels sharing the LLM x task rows; one legend above."""
        contrasts, terms = self.inputs()
        rows = row_order(contrasts)
        s = self.style
        fig, (left, right) = plt.subplots(1, 2, figsize=(s.column_in, 2.45), sharey=True,
                                          gridspec_kw={"width_ratios": [1.9, 1]})
        self.dst_panel(left, contrasts, terms, rows)
        self.grammar_panel(right, contrasts, rows)
        left.set_yticks(range(len(rows)))
        left.set_yticklabels([llm_task(m, t) for m, t in rows])
        left.invert_yaxis()
        handles = [h for ax in (left, right) for h in ax.get_legend_handles_labels()[0]]
        labels = [lab for ax in (left, right) for lab in ax.get_legend_handles_labels()[1]]
        fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=5.5, bbox_to_anchor=(0.55, 1.0),
                   handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
        fig.supxlabel("Energy change vs plain JSON (%)", fontsize=6.5, color=s.text, y=0.02)
        fig.tight_layout(rect=(0, 0.04, 1, 0.86), w_pad=0.5)
        return self.save(fig, output_dir)


class FormatsTable(PaperTable):
    """Four tasks per LLM: DST energy / F1 / F1 per J and the grammar arm's energy and F1 against plain JSON.

    NER and MasakhaNER come from F0 (``format_f0_contrasts.py``), EE and RE from the serving grid
    (``format_grid_contrasts.py``); Holm within each of the two families.
    """

    name = "tab_formats"
    grid_source = "energy_model/2026-11-30_format_grid/grid_contrasts.csv"

    def contrasts(self) -> pd.DataFrame:
        """F0 and grid contrasts with disjoint tasks."""
        f0 = self.read(Rq2Formats.contrasts_source)
        f0 = f0[f0["pairing"] == "F0 arm vs F0 plain JSON"]
        grid = self.read(self.grid_source)
        assert not set(f0["task"]) & set(grid["task"]), "a task appears in F0 and in the grid"
        out = pd.concat([f0, grid], ignore_index=True)
        assert len(out) == 2 * len(LLM) * len(TASK), "expected two arms per LLM x task"
        return out

    def write(self, output_dir: Path) -> Path:
        """Rows = LLM x task; Welch / bootstrap numbers; bold = Holm-detected energy change."""
        contrasts = self.contrasts()
        lines = [r"\begin{tabular}{l rlrr rlr}", r"\toprule",
                 r" & \multicolumn{4}{c}{DST vs JSON} & \multicolumn{3}{c}{Grammar vs JSON} \\",
                 r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
                 r"LLM, task & $E$ & 90\,\% CI & F1 & F1/J & $E$ & 90\,\% CI & F1 \\",
                 r" & \% & \% & pp & \% & \% & \% & pp \\", r"\midrule"]
        for model, task in row_order(contrasts):
            pair = contrasts[(contrasts["model"] == model) & (contrasts["task"] == task)].set_index("arm")
            dst, grammar = pair.loc["dst/none"], pair.loc["json/xgrammar"]
            lines.append(" & ".join([llm_task(model, task), self.energy(dst), self.interval(dst), signed(dst["f1_delta_pp"]),
                                     signed(dst["f1_per_j_pct"], 0), self.energy(grammar), self.interval(grammar),
                                     signed(grammar["f1_delta_pp"])]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)

    @staticmethod
    def energy(row: pd.Series) -> str:
        """Energy change in %, bold when Holm-detected at 90 %."""
        text = signed(row["measured_pct"])
        return rf"\textbf{{{text}}}" if row["measured_p_holm"] < 0.10 else text

    @staticmethod
    def interval(row: pd.Series) -> str:
        """90 % Welch interval of the energy change."""
        return f"[{signed(row['measured_low'])}, {signed(row['measured_high'])}]"


class Rq2Serving(PaperFigure):
    """Every serving cell vs the default (512 running requests, 16,384 batched tokens), plain JSON, same requests in
    both cells (``mechanism.py`` strata): energy change against run-time change. The grey band is the energy change
    that the run-time change alone causes at the loaded-idle power (static share of a run, 10th-90th percentile over
    the cells); a point off the band changed the energy above idle (computation and memory traffic).
    """

    name = "rq2_serving"
    source = "energy_model/2026-11-14_ladder2/mechanism_serving.csv"
    reference = "512/16384"
    task_markers = {"ner": "o", "masakha": "s", "ee": "^", "re": "D"}
    # Gemma-12B last, so its few off-band points are drawn on top of the cluster.
    draw_order = ("gemma-4-E4B-it", "qwen-3.5-35B-A3B", "llama-3-3-70B-it", "gemma-4-12B-it")
    x_limits, y_limits = (-20.0, 75.0), (-13.0, 23.0)
    band = "#e3e3e3"
    # (LLM, tasks, setting, label, text position): labelled cells with setting and cause, one arrow per task.
    examples = (("gemma-4-E4B-it", ("ner",), "256/16384", "Gemma-E4B NER, 256 seqs: GPU idles\nbetween short steps, same work", (22, 15)),
                ("gemma-4-E4B-it", ("masakha", "re"), "256/16384", "Gemma-E4B MasakhaNER, RE,\n256 seqs: same cause", (40, -3.5)),
                ("gemma-4-E4B-it", ("ner",), "768/16384", "Gemma-E4B NER,\n768 seqs: fuller\nsteps, shorter\nrun, same work", (-19, 8.5)),
                ("llama-3-3-70B-it", ("ner",), "256/16384", "Llama-70B NER, 256 seqs: fewer requests\nshare each weight read (more work)",
                 (-19, 19)),
                ("gemma-4-12B-it", ("re",), "256/16384", "Gemma-12B RE, 256 seqs:\nfewer preemptions (less work)", (12, -9.5)))

    def cells(self) -> pd.DataFrame:
        """Return the plain-JSON serving contrasts with run-time change and the static part (points)."""
        table = self.read(self.source)
        table = table[(table["file_type"] == "json") & (table["decoding"] == "none")]
        assert (table["reference"] == self.reference).all() and not (table["level"] == self.reference).any()
        assert len(table) == 116, f"expected 116 JSON serving contrasts, got {len(table)}"
        table = table.assign(time_pct=100 * (table["time_s"] / table["time_s_ref"] - 1),
                             static_pts=table["static_time_pct"] + table["static_idle_pct"])
        assert (table["static_pts"] + table["dynamic_pct"] - table["d_energy_pct"]).abs().max() < 1e-6, "parts"
        assert_within(table["time_pct"], *self.x_limits, "run time")
        assert_within(table["d_energy_pct"], *self.y_limits, "energy")
        return table

    def static_slope(self, table: pd.DataFrame) -> tuple[float, float]:
        """10th and 90th percentile of the static part per run-time change (cells with a clear time change)."""
        clear = table[table["time_pct"].abs() > 3]
        ratio = clear["static_pts"] / clear["time_pct"]
        low, high = ratio.quantile(0.1), ratio.quantile(0.9)
        assert 0 < low < high < 0.5, f"implausible static share {low:.2f}..{high:.2f}"
        return low, high

    def write(self, output_dir: Path) -> Path:
        """One panel: band of idle power x run-time change, all cells, one labelled example per mechanism."""
        s, table = self.style, self.cells()
        fig, ax = plt.subplots(figsize=(s.column_in, 2.7))
        x = np.array(self.x_limits)
        low, high = self.static_slope(table)
        ax.fill_between(x, low * x, high * x, color=self.band, lw=0, zorder=0)
        for model in self.draw_order:
            for row in table[table["model"] == model].itertuples():
                ax.plot(row.time_pct, row.d_energy_pct, self.task_markers[row.task], ms=3.2,
                        mfc=LLM_COLOR[model], mec="white", mew=0.3, zorder=3)
        for model, tasks, level, label, (tx, ty) in self.examples:
            for task in tasks:
                row = table[(table["model"] == model) & (table["task"] == task) & (table["level"] == level)]
                assert len(row) == 1, f"one example cell expected: {model} {task}"
                r = row.iloc[0]
                # The label is drawn once; further tasks get an arrow only.
                ax.annotate(label if task == tasks[0] else "", (r["time_pct"], r["d_energy_pct"]), (tx, ty),
                            fontsize=5.3, color=LLM_COLOR[model], va="center",
                            arrowprops={"arrowstyle": "->", "color": LLM_COLOR[model], "lw": 0.5, "shrinkB": 2.5})
        ax.set_xlim(*self.x_limits)
        ax.set_ylim(*self.y_limits)
        ax.axhline(0, color=s.grid, lw=0.6, zorder=0)
        ax.axvline(0, color=s.grid, lw=0.6, zorder=0)
        ax.set_xlabel("Run-time change vs default serving setting (%)", fontsize=6.2)
        ax.set_ylabel("Energy change vs default (%)", fontsize=6.2)
        s.clean(ax)
        self.legend(fig)
        fig.tight_layout(pad=0.4, rect=(0, 0.2, 1, 1))
        return self.save(fig, output_dir)

    def legend(self, fig: plt.Figure) -> None:
        """Band meaning first, then LLM colours and task markers."""
        s = self.style
        handles = [Patch(facecolor=self.band, label="only the run time changed (idle power × run-time change, same work)")]
        handles += [plt.Line2D([], [], marker="s", ls="", ms=4, color=c, label=LLM[m]) for m, c in LLM_COLOR.items()]
        handles += [plt.Line2D([], [], marker=mk, ls="", ms=3.5, color=s.text, label=TASK[t])
                    for t, mk in self.task_markers.items()]
        first = fig.legend(handles=handles[:1], loc="lower center", bbox_to_anchor=(0.5, 0.115), fontsize=5.8,
                           handlelength=1.6)
        fig.add_artist(first)
        fig.legend(handles=handles[1:], loc="lower center", ncol=4, fontsize=5.8, handletextpad=0.2,
                   columnspacing=0.8, borderpad=0.1)


# ---------------------------------------------------------------- RQ4


class Rq4Bfcl(PaperFigure):
    """Frozen IE equation on every BFCL serving cell: signed error with its 90 % t interval, per LLM."""

    name = "rq4_bfcl"
    source = "energy_model/2026-11-28_bfcl_intervals/transfer_intervals.csv"
    training = "IE B0"
    threshold_max = 20.0

    def write(self, output_dir: Path) -> Path:
        """Four panels (LLM); x = serving cell (max_num_seqs / batched tokens), colour = protocol."""
        cells, s = self.read(self.source), self.style
        cells = cells[(cells["rung"] == self.selection.final_rung) & (cells["source"] == self.training)]
        assert set(cells["model"]) == set(LLM), "an LLM is missing"
        assert cells[["error_low_pct", "error_high_pct"]].abs().max().max() < self.threshold_max, "a bound exceeds 20 %"
        fig, axes = plt.subplots(1, 4, figsize=(s.column_in, 1.6), sharey=True)
        protocols = {"fc": s.series[0], "pycall": s.series[1]}
        for ax, model in zip(axes, LLM, strict=True):
            part = cells[cells["model"] == model]
            levels = sorted(set(zip(part["max_num_seqs"], part["max_num_batched_tokens"], strict=True)))
            for (protocol, color), shift in zip(protocols.items(), (-0.15, 0.15), strict=True):
                one = part[part["file_type"] == protocol]
                x = [levels.index(c) + shift for c in zip(one["max_num_seqs"], one["max_num_batched_tokens"], strict=True)]
                ax.errorbar(x, one["signed_error_pct"], yerr=[one["signed_error_pct"] - one["error_low_pct"],
                                                              one["error_high_pct"] - one["signed_error_pct"]],
                            fmt="o", ms=2.2, color=color, elinewidth=0.5, capsize=0, label=protocol, zorder=3)
            for bound in (-self.threshold_max, self.threshold_max):
                ax.axhline(bound, color=s.muted, lw=0.5, ls=(0, (3, 2)), zorder=0)
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([])
            ax.set_xlabel(f"{len(levels)} cells", fontsize=5.5)
            ax.set_title(LLM[model], fontsize=6.5, color=s.text, pad=2)
            s.clean(ax, zero="y")
        axes[0].set_ylabel("Prediction error (%)")
        axes[0].set_ylim(-22, 22)
        # Gemma-E4B serves both protocols, so its panel holds both legend entries.
        handles, labels = axes[0].get_legend_handles_labels()
        assert labels == ["fc", "pycall"], "first panel lacks a protocol"
        fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=5.5, bbox_to_anchor=(0.55, 1.0),
                   handletextpad=0.2)
        fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.3)
        return self.save(fig, output_dir)


# ---------------------------------------------------------------- §8


class NodeBoundary(PaperFigure):
    """Node vs GPU energy: measured ratio over X0's active windows, and the placement example at both boundaries."""

    name = "node_boundary"
    windows_source = "node_power/2026-11-26_x0/node_windows.csv"
    placement_source = "node_power/2026-11-27_x0q/fp8_vs_bf16.csv"

    def ratios(self) -> pd.DataFrame:
        """Per X0 run: node energy / GPU (DCGM) energy summed over its active windows."""
        windows = self.read(self.windows_source)
        assert windows["node_j"].notna().all(), "windows without node energy"
        runs = windows.groupby(["model", "task", "file_type", "constraint", "repetition"])[["node_j", "energy_j"]].sum()
        return runs.assign(ratio=runs["node_j"] / runs["energy_j"]).reset_index()

    def placement(self) -> pd.DataFrame:
        """Llama 70B with FP8 weights (bf16 KV) on 1 and 2 GPUs vs BF16 on 2 GPUs: GPU and node energy change."""
        table = self.read(self.placement_source)
        table = table[(table["model"] == "llama") & (table["kv"] == "bf16")]
        assert len(table) == 4, "expected NER / RE x 1 / 2 GPUs"
        table = table.assign(gpu_pct=100 * (table["gpu_ratio"] - 1), node_pct=100 * (table["node_ratio"] - 1))
        assert table[["gpu_pct", "node_pct"]].stack().between(-55, 20).all(), "placement change outside the axis"
        return table

    def write(self, output_dir: Path) -> Path:
        """Left: ratio strip per LLM x task; right: dumbbell GPU vs node change of the placement example."""
        ratios, placement, s = self.ratios(), self.placement(), self.style
        fig, (left, right) = plt.subplots(1, 2, figsize=(s.column_in, 1.8), gridspec_kw={"width_ratios": [1.15, 1]})
        rows = row_order(ratios)
        for yi, (model, task) in enumerate(rows):
            values = ratios[(ratios["model"] == model) & (ratios["task"] == task)]["ratio"]
            left.scatter(values, np.full(len(values), yi), s=6, color=s.series[0], edgecolors="white", linewidths=0.3)
        left.set_yticks(range(len(rows)))
        left.set_yticklabels([llm_task(m, t) for m, t in rows])
        left.invert_yaxis()
        left.set_xlabel("Node / GPU energy (X0 runs)")
        left.set_title("Whole node vs GPUs", fontsize=6.5, color=s.text, pad=2)
        s.clean(left)
        labels = []
        for yi, row in enumerate(placement.sort_values(["n_gpus", "task"], ascending=[False, True]).itertuples()):
            right.plot([row.gpu_pct, row.node_pct], [yi, yi], color=s.grid, lw=1.2, zorder=1)
            right.scatter([row.gpu_pct], [yi], s=12, color=s.series[0], zorder=3, label="GPU" if yi == 0 else None)
            right.scatter([row.node_pct], [yi], s=12, color=s.series[1], zorder=3, label="node" if yi == 0 else None)
            labels.append(f"{TASK[row.task]}, {row.n_gpus} GPU{'s' if row.n_gpus > 1 else ''}")
        right.set_yticks(range(len(labels)))
        right.set_yticklabels(labels)
        right.invert_yaxis()
        right.set_xlabel("vs BF16, 2 GPUs (%)")
        assert_within(placement[["gpu_pct", "node_pct"]].to_numpy().ravel(), -55, 20, "placement panel")
        right.set_xlim(-55, 20)
        right.set_title("Llama-70B FP8", fontsize=6.5, color=s.text, pad=2)
        s.clean(right, zero="x")
        handles, names = right.get_legend_handles_labels()
        fig.legend(handles, names, loc="upper right", ncol=2, fontsize=5.5, handletextpad=0.1, columnspacing=0.6,
                   bbox_to_anchor=(1.0, 1.0))
        fig.tight_layout(rect=(0, 0, 0.98, 0.9), w_pad=0.6)
        return self.save(fig, output_dir)


# ---------------------------------------------------------------- §3 and §8 tables


@dataclass(frozen=True)
class TaskRow:
    """One task of the setup table: what the windows cannot tell (dataset, metric, citation)."""

    task: str
    label: str
    dataset: str
    cite: str
    metric: str


class SetupTable(PaperTable):
    """Tasks and served LLMs: languages, prompt styles and requests per run counted from the windows."""

    name = "tab_setup"
    ie_source = "energy_model/2026-11-14_ladder2/windows.csv"
    bfcl_source = "energy_model/2026-11-18_bfcl/windows.csv"
    tasks = (TaskRow("ner", "NER", "XTREME PAN-X", "hu2020xtreme,pan2017crosslingual", "entity F1"),
             TaskRow("masakha", "MasakhaNER", "MasakhaNER 2.0", "adelani2022masakhaner2", "entity F1"),
             TaskRow("ee", "EE", "RAMS 1.0c", "ebner2020rams", "argument F1"),
             TaskRow("re", "RE", "DocRED / Re-DocRED", "yao2019docred,tan2022redocred", "relation F1"))
    models = (("gemma-4-E4B-it", "gemma4"), ("gemma-4-12B-it", "gemma4"), ("qwen-3.5-35B-A3B", "qwen35"),
              ("llama-3-3-70B-it", "llama3"))
    cites = {"gemma4": "gemmateam2026gemma4", "qwen35": "qwenteam2026qwen35", "llama3": "grattafiori2024llama3"}

    def task_lines(self, windows: pd.DataFrame, bfcl: pd.DataFrame) -> list[str]:
        """One line per IE task and one for BFCL: dataset, languages, prompt styles, requests per run, metric."""
        lines = []
        for row in self.tasks:
            part = windows[windows["task"] == row.task]
            assert len(part), f"no windows of {row.task}"
            runs = part.groupby(["study", "cell", "repetition"]).agg(requests=("n_requests", "sum"),
                                                                     prompts=("prompt", "nunique"))
            assert runs["prompts"].nunique() == 1, f"{row.task}: prompt styles differ between runs"
            lines.append(f"{row.label} & {row.dataset}~\\cite{{{row.cite}}} & {part['group'].nunique()} & "
                         f"{int(runs['prompts'].iloc[0])} & {thousands(runs['requests'].median())} & {row.metric} \\\\")
        runs = bfcl.groupby(["model", "file_type", "max_num_seqs", "max_num_batched_tokens", "repetition"])["n_requests"].sum()
        assert runs.nunique() == 1, "BFCL runs differ in size"
        lines.append(f"BFCL & BFCL v4, AST~\\cite{{patil2025bfcl}} & 1 & 1 & {thousands(runs.iloc[0])} & accuracy \\\\")
        return lines

    def model_line(self, windows: pd.DataFrame) -> str:
        """The served LLMs with their GPU count (from the windows) and citations."""
        gpus = windows.groupby("model")["n_gpus"].unique()
        assert all(len(g) == 1 for g in gpus), "an LLM served on several GPU counts"
        items = [f"{LLM[m]} ({int(gpus[m][0])} GPU{'s' if gpus[m][0] > 1 else ''})~\\cite{{{self.cites[c]}}}"
                 for m, c in self.models]
        return "LLMs: " + ", ".join(items) + "."

    def grid_line(self, windows: pd.DataFrame) -> str:
        """Serving grid, formats and repetitions as counted in the windows."""
        seqs, tokens = sorted(windows["max_num_seqs"].unique()), sorted(windows["max_num_batched_tokens"].unique())
        reps = windows.groupby(["study", "cell"])["repetition"].nunique()
        assert reps.min() == reps.max(), "repetitions differ between cells"
        return (f"Grid: \\texttt{{max\\_num\\_seqs}} {'/'.join(map(str, seqs))} $\\times$ "
                f"\\texttt{{max\\_num\\_batched\\_tokens}} {'/'.join(map(str, tokens))} (Qwen without 768); "
                f"{int(reps.iloc[0])} repetitions per cell (BFCL 3); greedy decoding; vLLM 0.26 on H100 94\\,GB.")

    def write(self, output_dir: Path) -> Path:
        """Task rows, then the LLM, grid and hardware lines spanning the table."""
        windows = self.read(self.ie_source)
        bfcl = self.read(self.bfcl_source)
        lines = [r"\begin{tabular}{l l r r r l}", r"\toprule",
                 r"Task & Dataset & Lang. & Prompts & Requests/run & Metric \\", r"\midrule",
                 *self.task_lines(windows, bfcl), r"\midrule",
                 rf"\multicolumn{{6}}{{p{{0.95\linewidth}}}}{{{self.model_line(windows)}}} \\",
                 rf"\multicolumn{{6}}{{p{{0.95\linewidth}}}}{{{self.grid_line(windows)}}} \\",
                 r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)


@dataclass(frozen=True)
class MainColumn:
    """One numeric column of the summary table: source column, decimals, signed or not, bold flag column."""

    key: str
    digits: int
    signed: bool = False
    bold: str | None = None


class MainTable(PaperTable):
    """Summary per LLM x task (after §5): token profile at the default setting (plain JSON, 512 / 16,384, B0 serving
    studies), prefill share of the predicted energy (term shares, all plain-JSON windows), mean cell error of the final
    equation on a held-out task, DST and grammar against plain JSON (energy, DST F1 per joule; bold = Holm-detected),
    energy spread of the serving grid (plain JSON), and the energy / TPOT trade-off of the serving grid (plain JSON):
    extra energy of the TPOT-best cell over the energy-best cell, and extra TPOT of the energy-best cell.
    """

    name = "tab_main"
    windows_source = "energy_model/2026-11-14_ladder2/windows.csv"
    errors_source = "energy_model/2026-11-14_ladder2/cell_errors.csv"
    shares_source = "energy_model/2026-12-02_term_shares/term_shares_per_llm.csv"
    serving_source = "energy_model/2026-11-27_serving_range/serving_keys.csv"
    choice_source = "energy_model/2026-11-25_performance/performance_choice.csv"
    studies = ("B0_serving_sweep", "B0_serving_sweep_ner_postfix", "B0_serving_sweep_ee_postfix")
    default = (512, 16384)
    columns = (MainColumn("prompt", 0), MainColumn("output", 0), MainColumn("running", 0), MainColumn("preempt", 0),
               MainColumn("prefill", 0), MainColumn("error", 1), MainColumn("dst_e", 1, True, "dst_det"),
               MainColumn("dst_f1j", 0, True), MainColumn("gram_e", 1, True, "gram_det"),
               MainColumn("speed_cost", 1), MainColumn("saving_cost", 0))

    def profile(self) -> pd.DataFrame:
        """Tokens per request, mean running requests and preemptions per 1,000 requests at the default cell."""
        w = self.read(self.windows_source)
        w = w[(w["file_type"] == "json") & (w["decoding"] == "none") & w["study"].isin(self.studies)
              & (w["max_num_seqs"] == self.default[0]) & (w["max_num_batched_tokens"] == self.default[1])]
        sums = w.groupby(["model", "task"])[["n_requests", "n_prompt_tokens_computed", "n_gen_tokens", "preemptions"]].sum()
        assert (sums["n_requests"] > 0).all() and len(sums) == len(LLM) * len(TASK), "default cell missing"
        assert (w.groupby(["model", "task"])["repetition"].nunique() == 7).all(), "expected 7 repetitions"
        return pd.DataFrame({"prompt": sums["n_prompt_tokens_computed"] / sums["n_requests"],
                             "output": sums["n_gen_tokens"] / sums["n_requests"],
                             "running": w.groupby(["model", "task"])["running_mean"].mean(),
                             "preempt": 1000 * sums["preemptions"] / sums["n_requests"]})

    def errors(self) -> pd.Series:
        """Mean cell error of the final equation on a held-out task, per LLM x task."""
        e = self.read(self.errors_source)
        e = e[(e["evaluation"] == "held-out task") & (e["rung"] == self.selection.final_rung)
              & (e["estimator"] == self.selection.estimator)]
        assert len(e) == 468, f"expected 468 held-out-task cells, got {len(e)}"
        return e.groupby(["model", "task"])["cell_ape_pct"].mean().rename("error")

    def levers(self) -> pd.DataFrame:
        """DST and grammar contrasts, serving spread and the energy / TPOT costs, per LLM x task (plain JSON keys)."""
        c = FormatsTable(self.data, self.style, self.selection).contrasts().set_index(["model", "task"])
        dst, gram = c[c["arm"] == "dst/none"], c[c["arm"] == "json/xgrammar"]
        keys = self.read(self.serving_source)
        keys = keys[(keys["file_type"] == "json") & (keys["decoding"] == "none")].set_index(["model", "task"])
        choice = self.read(self.choice_source)
        choice = choice[(choice["metric"] == "tpot_s") & (choice["file_type"] == "json")
                        & (choice["decoding"] == "none")].set_index(["model", "task"])
        for frame, what in ((dst, "DST"), (gram, "grammar"), (keys, "serving"), (choice, "TPOT choice")):
            assert len(frame) == len(LLM) * len(TASK) and frame.index.is_unique, f"one {what} row per LLM x task"
        return pd.DataFrame({"dst_e": dst["measured_pct"], "dst_det": dst["measured_p_holm"] < 0.10,
                             "dst_f1j": dst["f1_per_j_pct"], "gram_e": gram["measured_pct"],
                             "gram_det": gram["measured_p_holm"] < 0.10, "spread": keys["energy_spread_pct"],
                             "speed_cost": choice["energy_penalty_pct"], "saving_cost": choice["metric_penalty_pct"]})

    def cell(self, row: pd.Series, column: MainColumn) -> str:
        """Format one number; bold when its change was detected."""
        value = float(row[column.key])
        text = signed(value, column.digits) if column.signed else f"{value:,.{column.digits}f}".replace(",", "{,}")
        return rf"\textbf{{{text}}}" if column.bold and bool(row[column.bold]) else text

    def write(self, output_dir: Path) -> Path:
        """Rows = LLM x task grouped by LLM; four column groups."""
        shares = self.read(self.shares_source).rename(columns={"group": "task"}).set_index(["model", "task"])
        table = self.profile().join(shares["prefill_pct"].rename("prefill")).join(self.errors()).join(self.levers())
        assert not table.drop(columns=["dst_det", "gram_det"]).isna().any().any(), "missing value in the main table"
        head = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll rrrr rr rrr rr@{}}", r"\toprule",
                r" & & \multicolumn{4}{c}{Job at the default setting} & \multicolumn{2}{c}{Energy model}"
                r" & \multicolumn{3}{c}{Format vs JSON} & \multicolumn{2}{c}{Energy vs TPOT} \\",
                r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(lr){12-13}",
                r"LLM & Task & Prompt & Output & Running & Preempt. & Prefill & Error & DST $E$ & DST F1/J"
                r" & Constr.\ $E$ & \shortstack{Energy cost\\of speed} & \shortstack{Speed cost of\\saving energy} \\",
                r" & & tok. & tok. & req. & per 1k & \% & \% & \% & \% & \% & \% & \% \\", r"\midrule"]
        body = []
        for i, (model, task) in enumerate(row_order(table.reset_index())):
            # The LLM is named on the first of its four rows; a small gap separates the LLMs.
            first = i % len(TASK) == 0
            if first and i:
                body.append(r"\addlinespace")
            row = table.loc[(model, task)]
            label = f"{LLM[model] if first else ''} & {TASK[task]}"
            body.append(f"{label} & " + " & ".join(self.cell(row, c) for c in self.columns) + r" \\")
        lines = head + body + [r"\bottomrule", r"\end{tabular*}", ""]
        return self.save("\n".join(lines), output_dir)


class BoundaryTable(PaperTable):
    """Each RQ's headline result at the GPU, allocation and node boundary."""

    name = "tab_boundary"
    root = "energy_model/2026-11-26_boundary"
    granularity = "node_power/2026-11-26_x0/allocation_granularity.csv"
    boundaries = ("gpu", "allocation", "node")

    def compare(self, name: str, header: list[int], index: list[int]) -> pd.DataFrame:
        """Read one two-row-header comparison table of the boundary run."""
        path = self.data / self.root / name
        assert path.is_file(), f"missing input {path}"
        return pd.read_csv(path, header=header, index_col=index)

    def energy_row(self) -> list[str]:
        """Energy at the boundary relative to the GPU boards (B0 windows, per study and LLM)."""
        table = self.read(self.granularity)
        span = {b: (table[f"{b}_over_gpu"].min(), table[f"{b}_over_gpu"].max()) for b in ("allocation", "node")}
        return ["Energy vs GPU boards", "1", *[f"{lo:.2f}--{hi:.2f}$\\times$" for lo, hi in span.values()]]

    def rq1_rows(self) -> list[list[str]]:
        """Final rung refitted per boundary: mean (max) cell error and the held-out-task thresholds passed."""
        ladder = self.compare("compare_rq1_ladder.csv", [0, 1], [0, 1])
        thresholds = self.compare("compare_rq1_thresholds.csv", [0, 1], [0, 1, 2]).loc["held-out task"]
        rows = []
        for evaluation, label in (("held-out cells", "RQ1 held-out cells, mean (max) \\%"),
                                  ("held-out task", "RQ1 held-out task, mean (max) \\%")):
            row = ladder.loc[(evaluation, self.selection.final_rung)]
            rows.append([label, *[f"{row[('mean_cell_ape', b)]:.1f} ({row[('max_cell_ape', b)]:.0f})" for b in self.boundaries]])
        passes = [f"{int(thresholds[('passes', b)].astype(bool).sum())}/{len(thresholds)}" for b in self.boundaries]
        return [*rows, ["RQ1 held-out task within thresholds", *passes]]

    def rq2_row(self) -> list[str]:
        """DST vs JSON energy change at the baseline cell, range over LLM x task."""
        formats = self.read(f"{self.root}/compare_rq2_formats.csv")
        dst = formats[formats["level"] == "dst/none"]
        assert len(dst), "no DST rows"
        return ["RQ2 DST vs JSON energy (B0, all tasks), \\%", *[f"{signed(dst[b].min(), 0)}\\dots{signed(dst[b].max(), 0)}"
                                               for b in self.boundaries]]

    def rq3_rows(self) -> list[list[str]]:
        """Same cell best for energy and for run time / throughput; energy cost of the TPOT-best cell (median)."""
        perf = self.compare("compare_rq3_performance.csv", [0, 1], [0])
        same = perf.loc["throughput_tok_s"]
        tpot = perf.loc["tpot_s"]
        return [["RQ3 energy-best = throughput-best, \\% of keys", *[f"{100 * same[('same_cell_share', b)]:.0f}" for b in self.boundaries]],
                ["RQ3 energy cost of TPOT-best cell, median \\%", *[f"{tpot[('energy_penalty_median', b)]:.1f}" for b in self.boundaries]]]

    def rq4_row(self) -> list[str]:
        """Frozen final rung on BFCL: source x LLM pairs within the pre-set thresholds."""
        cells = []
        for boundary in self.boundaries:
            summary = pd.read_csv(self.data / self.root / boundary / "bfcl_transfer" / "transfer_summary.csv")
            final = summary[(summary["rung"] == self.selection.final_rung) & summary["source"].str.startswith("IE")]
            assert len(final) == 8, f"{boundary}: expected 2 sources x 4 LLMs"
            misses = final[~final["passes"].astype(bool)]
            # Agreed wording (decisions register 2026-11-28): the count plus the LLM that almost passes, with its medians.
            note = "" if misses.empty else " (" + ", ".join(
                f"{LLM[m]} almost: {'/'.join(f'{v:.1f}' for v in part['median_pct'])}\\,\\%"
                for m, part in misses.groupby("model")) + ")"
            cells.append(f"{int(final['passes'].astype(bool).sum())}/{len(final)}{note}")
        return ["RQ4 BFCL within thresholds (source $\\times$ LLM)", *cells]

    def write(self, output_dir: Path) -> Path:
        """Rows = result, columns = boundary."""
        rows = [self.energy_row(), *self.rq1_rows(), self.rq2_row(), *self.rq3_rows(), self.rq4_row()]
        lines = [r"\begin{tabular}{l rrr}", r"\toprule", r" & GPU & Allocation & Node \\", r"\midrule",
                 *[" & ".join(row) + r" \\" for row in rows], r"\bottomrule", r"\end{tabular}", ""]
        return self.save("\n".join(lines), output_dir)


ARTIFACTS: tuple[type[PaperArtifact], ...] = (Rq1PredictiveByLlm, MainTable, CbSchedule, Rq1PrefillShare, PrefillShareTable, Rq2Tokens, TwoWaysTable, SetupTable, Rq1Ladder, Rq1Predictive, PublishedFormsTable, Rq1Table, Rq1TablePoint,
                                              PredictiveTable, PredictiveTablePoint, Rq2Formats, FormatsTable, Rq2Serving, Rq4Bfcl,
                                              NodeBoundary, BoundaryTable)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"), help="repository data root")
    parser.add_argument("--output-dir", type=Path, default=Path("paper/ics2027"))
    parser.add_argument("--only", nargs="*", choices=[a.name for a in ARTIFACTS], default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Build the requested artifacts and print their paths."""
    args = parse_args(argv)
    style, selection = Style(), Selection.from_config()
    style.apply()
    for artifact in ARTIFACTS:
        if args.only is None or artifact.name in args.only:
            print(artifact(args.data, style, selection).write(args.output_dir))


if __name__ == "__main__":
    main()
