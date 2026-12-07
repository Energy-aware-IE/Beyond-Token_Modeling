"""Column names and the typed record of one measurement window."""

from __future__ import annotations

from dataclasses import dataclass

# Design columns (identify the configuration of a window).
STUDY = "study"
CELL = "cell"
REPETITION = "repetition"
PROMPT = "prompt"
GROUP = "group"
TASK = "task"
MODEL = "model"
FILE_TYPE = "file_type"
CONSTRAINT = "constraint"
BACKEND = "backend"
KV_DTYPE = "kv_dtype"
SCHEME = "scheme"
MAX_NUM_SEQS = "max_num_seqs"
MAX_BATCHED_TOKENS = "max_num_batched_tokens"
N_GPUS = "n_gpus"
NODE = "node"
# "post" when server_config.json records the client protocol (commit d6c5983 on), else "pre".
CLIENT_PROTOCOL = "client_protocol"

# Measured columns of a window.
N_REQUESTS = "n_requests"
N_PROMPT_TOKENS = "n_prompt_tokens"
N_GEN_TOKENS = "n_gen_tokens"
ENERGY_J = "energy_j"
TIME_S = "time_s"
POWER_W = "power_w"
CAP_HITS = "cap_hits"
RUNNING_MEAN = "running_mean"
WAITING_MEAN = "waiting_mean"
KV_USAGE_MEAN = "kv_usage_mean"
CLIENT_S = "client_s"
# vLLM counter increase over the window (serving_metrics.py): preempted requests (each one recomputed).
N_PREEMPTIONS = "preemptions"
# Feature columns (features.py): decode tokens shared by the running batch, recomputed tokens,
# KV reads of decode, cached prompt tokens, computed prompt tokens plus recomputed tokens.
OUT_PER_RUNNING = "out_per_running"
PREEMPT_RECOMPUTE = "preempt_recompute"
KV_READS = "kv_reads"
KV_READS_WINDOWED = "kv_reads_windowed"
N_PROMPT_CACHED = "n_prompt_tokens_cached"
PREFILL_WITH_RECOMPUTE = "prefill_with_recompute"
PREFILL_ATTENTION = "prefill_attention"
# Per-request output lengths (request_tokens.py): sum over the window's requests of T_out^2 / 2,
# the KV of already generated tokens read during decode.
OUT_SQ_HALF = "out_sq_half"
# Loaded-idle GPU power of the window's run (static_power.py) and the static energy P_idle · time_s.
P_IDLE_W = "p_idle_w"
E_STATIC_J = "e_static_j"

# Derived columns (collect.py): idle time inside the client window and computed prompt tokens.
IDLE_S = "idle_s"
N_PROMPT_COMPUTED = "n_prompt_tokens_computed"
COUNTER_PROMPT_RATIO = "counter_prompt_ratio"
COUNTER_GEN_RATIO = "counter_gen_ratio"
# Both counter ratios within this relative tolerance: the bracket saw only this window's requests.
COUNTERS_EXACT = "counters_exact"
COUNTER_TOLERANCE = 0.01

# Derived column: decoding backend, "none" when the output is unconstrained.
DECODING = "decoding"
# Reference levels of the categorical terms.
NO_CONSTRAINT = "none"


@dataclass(frozen=True)
class Window:
    """One measurement window: one request group of one prompt style of one repetition.

    Energy and time are the corrected (active-utilisation) values over the selected GPUs; tokens
    and requests are those of this window only.
    """

    study: str
    cell: str
    repetition: int
    prompt: str
    group: str
    task: str
    model: str
    file_type: str
    constraint: str
    backend: str
    kv_dtype: str
    scheme: str
    max_num_seqs: int
    max_num_batched_tokens: int
    n_gpus: int
    node: str
    client_protocol: str
    n_requests: int
    n_prompt_tokens: float
    n_gen_tokens: float
    energy_j: float
    time_s: float
    cap_hits: int
    running_mean: float
    waiting_mean: float
    kv_usage_mean: float
    running_max: float
    kv_usage_max: float
    client_s: float
    ttft_mean_s: float
    tpot_s: float
    e2e_latency_mean_s: float
    client_start: str
    client_end: str
    active_start: str
    active_end: str

    def __post_init__(self) -> None:
        """Fail early on a window that cannot carry an energy model."""
        assert self.n_requests > 0, f"{self.cell} rep{self.repetition} {self.group}: no requests"
        assert self.n_prompt_tokens > 0 and self.n_gen_tokens > 0, f"{self.cell} {self.group}: no tokens"
        assert self.energy_j > 0 and self.time_s > 0, f"{self.cell} {self.group}: non-positive energy/time"
        assert self.n_gpus >= 1, f"{self.cell}: n_gpus {self.n_gpus}"
