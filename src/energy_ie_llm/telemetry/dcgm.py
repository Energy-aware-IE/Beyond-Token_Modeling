"""UUID-scoped DCGM telemetry parsing and aggregation utilities."""

from __future__ import annotations

import csv
import math
import os
import re
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

from energy_ie_llm.telemetry.validation import TelemetryCollectionError


class DcgmValueDomain(ABC):
    """Interface deciding whether an available DCGM value lies in its field's domain."""

    @abstractmethod
    def contains(self, value: float) -> bool:
        """Return whether ``value`` (finite, not a DCGM int64 blank) is in the domain."""


@dataclass(frozen=True)
class FiniteDomain(DcgmValueDomain):
    """Accept every finite value; the domain of raw gauges with no tighter contract."""

    def contains(self, value: float) -> bool:
        """Return ``True``: finiteness is checked before any domain."""
        return True


@dataclass(frozen=True)
class NonNegativeDomain(DcgmValueDomain):
    """Accept values >= 0, e.g. throttling-duration counters."""

    def contains(self, value: float) -> bool:
        """Return whether ``value`` is non-negative."""
        return value >= 0.0


@dataclass(frozen=True)
class NonNegativeIntegerDomain(DcgmValueDomain):
    """Accept non-negative integers, e.g. the last XID error code."""

    def contains(self, value: float) -> bool:
        """Return whether ``value`` is a non-negative integer."""
        return value.is_integer() and value >= 0.0


@dataclass(frozen=True)
class IntegerRangeDomain(DcgmValueDomain):
    """Accept integers in a closed range, e.g. P-states 0..15."""

    low: int
    high: int

    def __post_init__(self) -> None:
        """Reject an empty range."""
        assert self.low <= self.high, f"empty integer range: [{self.low}, {self.high}]"

    def contains(self, value: float) -> bool:
        """Return whether ``value`` is an integer inside ``[low, high]``."""
        return value.is_integer() and self.low <= value <= self.high


@dataclass(frozen=True)
class UnitIntervalDomain(DcgmValueDomain):
    """Accept ratios in ``[0, 1]``: the DCGM profiling (DCP) activity fields.

    This also rejects DCGM's FP64 blank (2**47), which is what an uncollected
    profiling field reads as and which the int64 blank check does not catch.
    """

    def contains(self, value: float) -> bool:
        """Return whether ``value`` is a ratio."""
        return 0.0 <= value <= 1.0


@dataclass(frozen=True)
class PositiveDomain(DcgmValueDomain):
    """Accept values > 0, e.g. clock frequencies: a running GPU never clocks at 0 MHz."""

    def contains(self, value: float) -> bool:
        """Return whether ``value`` is strictly positive."""
        return value > 0.0


# gpu_metrics.csv schema versions. A version adds columns and never removes any, so
# a reader can fill the columns a file predates. Version 1 (six energy/utilisation
# fields) is no longer readable; see ``MIN_READABLE_GPU_METRICS_SCHEMA``.
GPU_METRICS_SCHEMA_ENERGY = 1
GPU_METRICS_SCHEMA_THROTTLING = 2
GPU_METRICS_SCHEMA_ACTIVITY = 3


@dataclass(frozen=True)
class DcgmMetricSpec:
    """Describe one DCGM metric exposed by the GPU scraper.

    Attributes:
        key: Column name in ``gpu_metrics.csv``.
        field_name: Exact DCGM exporter field name.
        prometheus_type: Exporter metric type, ``counter`` or ``gauge``.
        help_message: Exporter help text, mirrored in the collectors CSV.
        domain: Value domain an available sample must lie in.
        since_schema: First ``gpu_metrics.csv`` schema version with this column.
        required: Whether a missing or invalid sample fails collection; an optional
            one is written as an empty cell instead.
        checked_at_startup: Whether the exporter readiness check must see a sample
            of this field before vLLM starts, so a node that cannot deliver it at
            all fails before the model loads even though single samples may be blank.
    """

    key: str
    field_name: str
    prometheus_type: str
    help_message: str
    domain: DcgmValueDomain
    since_schema: int
    required: bool = True
    checked_at_startup: bool = False

    def __post_init__(self) -> None:
        """Validate the declarative metric specification."""
        assert self.key, "DCGM metric key must not be empty"
        assert self.field_name.startswith("DCGM_FI_"), (
            f"invalid DCGM field name: {self.field_name!r}"
        )
        assert self.prometheus_type in {"counter", "gauge"}, (
            f"unsupported Prometheus metric type: {self.prometheus_type!r}"
        )
        assert self.help_message, "DCGM metric help message must not be empty"
        assert isinstance(self.domain, DcgmValueDomain), "DCGM metric domain must be a DcgmValueDomain"
        assert self.since_schema >= GPU_METRICS_SCHEMA_ENERGY, (
            f"invalid gpu_metrics schema version: {self.since_schema}"
        )
        assert isinstance(self.required, bool), "DCGM metric required flag must be boolean"
        assert not (self.required and self.checked_at_startup), (
            "a required DCGM metric is already enforced on every sample"
        )

    @property
    def is_profiling(self) -> bool:
        """Return whether this is a DCGM profiling (DCP) field."""
        return self.field_name.startswith("DCGM_FI_PROF_")


DCGM_METRIC_SPECS: tuple[DcgmMetricSpec, ...] = (
    DcgmMetricSpec(
        "gpu_util", "DCGM_FI_DEV_GPU_UTIL", "gauge", "GPU utilization (in %).",
        FiniteDomain(), GPU_METRICS_SCHEMA_ENERGY,
    ),
    DcgmMetricSpec(
        "fb_used", "DCGM_FI_DEV_FB_USED", "gauge", "Framebuffer memory used (in MiB).",
        FiniteDomain(), GPU_METRICS_SCHEMA_ENERGY,
    ),
    DcgmMetricSpec(
        "fb_free", "DCGM_FI_DEV_FB_FREE", "gauge", "Framebuffer memory free (in MiB).",
        FiniteDomain(), GPU_METRICS_SCHEMA_ENERGY,
    ),
    DcgmMetricSpec(
        "temperature", "DCGM_FI_DEV_GPU_TEMP", "gauge", "GPU temperature (in C).",
        FiniteDomain(), GPU_METRICS_SCHEMA_ENERGY,
    ),
    DcgmMetricSpec(
        "power_usage", "DCGM_FI_DEV_POWER_USAGE", "gauge", "Power draw (in W).",
        FiniteDomain(), GPU_METRICS_SCHEMA_ENERGY,
    ),
    DcgmMetricSpec(
        "energy_consumption",
        "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",
        "counter",
        "Total energy consumption since boot (in mJ).",
        FiniteDomain(),
        GPU_METRICS_SCHEMA_ENERGY,
    ),
    DcgmMetricSpec(
        "pstate",
        "DCGM_FI_DEV_PSTATE",
        "gauge",
        "Performance state (0 is highest; 15 is lowest).",
        IntegerRangeDomain(0, 15),
        GPU_METRICS_SCHEMA_THROTTLING,
    ),
    DcgmMetricSpec(
        "power_violation",
        "DCGM_FI_DEV_POWER_VIOLATION",
        "counter",
        "Throttling duration due to power constraints (in ns).",
        NonNegativeDomain(),
        GPU_METRICS_SCHEMA_THROTTLING,
    ),
    DcgmMetricSpec(
        "thermal_violation",
        "DCGM_FI_DEV_THERMAL_VIOLATION",
        "counter",
        "Throttling duration due to thermal constraints (in ns).",
        NonNegativeDomain(),
        GPU_METRICS_SCHEMA_THROTTLING,
    ),
    DcgmMetricSpec(
        "xid_errors",
        "DCGM_FI_DEV_XID_ERRORS",
        "gauge",
        "Value of the last XID error encountered.",
        NonNegativeIntegerDomain(),
        GPU_METRICS_SCHEMA_THROTTLING,
        required=False,
    ),
    # Activity fields (work item #13): what the SMs, tensor pipes and HBM are doing,
    # which DCGM_FI_DEV_GPU_UTIL ("a kernel was resident") cannot tell apart. They
    # serve regime analysis, not energy, so a bad sample is left empty rather than
    # failing the run; the analysis reports their coverage and longest gap.
    DcgmMetricSpec(
        "sm_active",
        "DCGM_FI_PROF_SM_ACTIVE",
        "gauge",
        "Ratio of cycles an SM has at least one warp assigned.",
        UnitIntervalDomain(),
        GPU_METRICS_SCHEMA_ACTIVITY,
        required=False,
        checked_at_startup=True,
    ),
    DcgmMetricSpec(
        "dram_active",
        "DCGM_FI_PROF_DRAM_ACTIVE",
        "gauge",
        "Ratio of cycles the device memory interface is active.",
        UnitIntervalDomain(),
        GPU_METRICS_SCHEMA_ACTIVITY,
        required=False,
        checked_at_startup=True,
    ),
    DcgmMetricSpec(
        "tensor_active",
        "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        "gauge",
        "Ratio of cycles any tensor pipe is active.",
        UnitIntervalDomain(),
        GPU_METRICS_SCHEMA_ACTIVITY,
        required=False,
        checked_at_startup=True,
    ),
    # Optional: kernel-launch shape rather than regime evidence. Probed on the cluster
    # H100 to share the activity fields' profiling pass without degrading them.
    DcgmMetricSpec(
        "sm_occupancy",
        "DCGM_FI_PROF_SM_OCCUPANCY",
        "gauge",
        "Ratio of resident warps to the maximum supported per SM.",
        UnitIntervalDomain(),
        GPU_METRICS_SCHEMA_ACTIVITY,
        required=False,
    ),
    # Clocks: the activity ratios count cycles, so the same ratio means less work
    # per second when a power cap lowers the clock.
    DcgmMetricSpec(
        "sm_clock", "DCGM_FI_DEV_SM_CLOCK", "gauge", "SM clock frequency (in MHz).",
        PositiveDomain(), GPU_METRICS_SCHEMA_ACTIVITY, required=False,
    ),
    DcgmMetricSpec(
        "mem_clock", "DCGM_FI_DEV_MEM_CLOCK", "gauge", "Memory clock frequency (in MHz).",
        PositiveDomain(), GPU_METRICS_SCHEMA_ACTIVITY, required=False,
    ),
)
assert len({spec.key for spec in DCGM_METRIC_SPECS}) == len(DCGM_METRIC_SPECS), (
    "DCGM metric keys must be unique"
)
assert len({spec.field_name for spec in DCGM_METRIC_SPECS}) == len(DCGM_METRIC_SPECS), (
    "DCGM field names must be unique"
)

DCGM_METRIC_SPECS_BY_KEY: dict[str, DcgmMetricSpec] = {spec.key: spec for spec in DCGM_METRIC_SPECS}
DCGM_METRIC_FIELD_NAMES: dict[str, str] = {spec.key: spec.field_name for spec in DCGM_METRIC_SPECS}
DCGM_REQUIRED_METRIC_KEYS: tuple[str, ...] = tuple(
    spec.key for spec in DCGM_METRIC_SPECS if spec.required
)
DCGM_OPTIONAL_METRIC_KEYS: tuple[str, ...] = tuple(
    spec.key for spec in DCGM_METRIC_SPECS if not spec.required
)
DCGM_STARTUP_FIELD_NAMES: tuple[str, ...] = tuple(
    spec.field_name for spec in DCGM_METRIC_SPECS if spec.checked_at_startup
)
DCGM_ACTIVITY_METRIC_KEYS: tuple[str, ...] = tuple(
    spec.key for spec in DCGM_METRIC_SPECS if spec.since_schema == GPU_METRICS_SCHEMA_ACTIVITY
)
# Per-request exporter timeout. The exporter answers in ~3 ms, but with the profiling
# fields it stalls up to ~0.3 s when a GPU goes from idle to busy (the cluster probe,
# work item #13); a timeout is fatal, so 1 s leaves margin over that spike.
DEFAULT_DCGM_HTTP_TIMEOUT_S = 1.0
DCGM_ENERGY_METRIC_NAME = "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION"
DCGM_INT64_BLANK_THRESHOLD = float(0x7FFFFFFFFFFFFFF0)
GPU_METRIC_IDENTITY_COLUMNS: tuple[str, ...] = ("timestamp", "gpu", "uuid", "pci_bus_id", "device")
GPU_METRIC_VALUE_COLUMNS: tuple[str, ...] = tuple(spec.key for spec in DCGM_METRIC_SPECS)
GPU_METRICS_LONG_COLUMNS: tuple[str, ...] = (*GPU_METRIC_IDENTITY_COLUMNS, *GPU_METRIC_VALUE_COLUMNS)
GPU_METRIC_AGGREGATIONS: dict[str, str] = {
    "gpu_util": "mean",
    "fb_used": "sum",
    "fb_free": "sum",
    "temperature": "max",
    "power_usage": "sum",
    "energy_consumption": "sum",
}


@dataclass(frozen=True)
class GpuMetricsCsvSchema:
    """One version of the ``gpu_metrics.csv`` column layout.

    Attributes:
        version: Schema version; the writer always emits the newest one.
        columns: Exact column set of a file written at this version.
    """

    version: int
    columns: tuple[str, ...]

    def has(self, key: str) -> bool:
        """Return whether files of this version carry metric ``key``."""
        return key in self.columns


def gpu_metrics_schema(version: int) -> GpuMetricsCsvSchema:
    """Return the column layout of one ``gpu_metrics.csv`` schema version."""
    return GpuMetricsCsvSchema(
        version=version,
        columns=(
            *GPU_METRIC_IDENTITY_COLUMNS,
            *(spec.key for spec in DCGM_METRIC_SPECS if spec.since_schema <= version),
        ),
    )


GPU_METRICS_SCHEMA_VERSION = max(spec.since_schema for spec in DCGM_METRIC_SPECS)
MIN_READABLE_GPU_METRICS_SCHEMA = GPU_METRICS_SCHEMA_THROTTLING
GPU_METRICS_SCHEMAS: tuple[GpuMetricsCsvSchema, ...] = tuple(
    gpu_metrics_schema(version)
    for version in range(MIN_READABLE_GPU_METRICS_SCHEMA, GPU_METRICS_SCHEMA_VERSION + 1)
)
assert GPU_METRICS_SCHEMAS[-1].columns == GPU_METRICS_LONG_COLUMNS, (
    "the newest gpu_metrics schema must be the layout the scraper writes"
)


def is_valid_dcgm_metric_value(field_name: str, raw_value: object) -> bool:
    """Return whether a metric value is available and in its field domain.

    Args:
        field_name: Metric key (``gpu_metrics.csv`` column), not the DCGM field name.
        raw_value: Raw sample value.

    Returns:
        ``True`` when the value parses, is finite, is not a DCGM blank, and lies in
        the spec's domain.
    """
    spec = DCGM_METRIC_SPECS_BY_KEY.get(field_name)
    assert spec is not None, f"unknown DCGM metric key: {field_name}"
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(value) or value >= DCGM_INT64_BLANK_THRESHOLD:
        return False
    return spec.domain.contains(value)


def invalid_required_dcgm_metric_value_fields(
    value_for: Callable[[str], object],
) -> tuple[str, ...]:
    """Return required fields whose values are unavailable or outside their domain."""
    return tuple(
        field_name
        for field_name in DCGM_REQUIRED_METRIC_KEYS
        if not is_valid_dcgm_metric_value(field_name, value_for(field_name))
    )


def optional_dcgm_metric_value(
    metrics: Mapping[str, DcgmMetric],
    field_name: str,
) -> float | None:
    """Return a valid optional metric value, or ``None`` when it is unavailable."""
    assert field_name in DCGM_OPTIONAL_METRIC_KEYS, f"required DCGM metric is not optional: {field_name}"
    metric = metrics.get(field_name)
    if metric is None or not is_valid_dcgm_metric_value(field_name, metric.value):
        return None
    return metric.value


SELECTED_GPU_IDENTITIES_ENV_VAR = "ENERGY_IE_SELECTED_GPU_IDENTITIES"
GPU_IDENTITY_QUERY_TIMEOUT_S = 30
GPU_IDENTITY_FIELD_SEPARATOR = "|"
GPU_IDENTITY_RECORD_SEPARATOR = ","


@dataclass(frozen=True)
class GpuIdentity:
    """Stable identity for one GPU visible to the current run.

    Attributes:
        uuid: NVML GPU UUID, the key DCGM labels its samples with.
        pci_bus_id: PCI bus id, kept for diagnostics and log correlation.
        index: NVML enumeration index within the probing context.
    """

    uuid: str
    pci_bus_id: str
    index: str

    def __post_init__(self) -> None:
        """Reject identities that cannot survive the environment wire form."""
        assert self.uuid, "GPU identity UUID must not be empty"
        separators = (GPU_IDENTITY_FIELD_SEPARATOR, GPU_IDENTITY_RECORD_SEPARATOR)
        for field_value in (self.uuid, self.pci_bus_id, self.index):
            assert not any(separator in field_value for separator in separators), (
                f"GPU identity field must not contain {separators}: {field_value!r}"
            )
            # ``parse`` strips each field, so padding here would break round-tripping.
            assert field_value == field_value.strip(), (
                f"GPU identity field must not be padded: {field_value!r}"
            )

    def serialize(self) -> str:
        """Return the wire form of this identity.

        Returns:
            ``uuid|pci_bus_id|index`` string used in the exported environment.
        """
        return GPU_IDENTITY_FIELD_SEPARATOR.join((self.uuid, self.pci_bus_id, self.index))

    @classmethod
    def parse(cls, text: str) -> GpuIdentity:
        """Parse one serialized identity record.

        Args:
            text: ``uuid|pci_bus_id|index`` record produced by ``serialize``.

        Returns:
            Parsed identity.

        Raises:
            TelemetryCollectionError: When the record is not a field triple.
        """
        fields = text.split(GPU_IDENTITY_FIELD_SEPARATOR)
        if len(fields) != 3:
            raise TelemetryCollectionError(f"malformed serialized GPU identity: {text!r}")
        uuid, pci_bus_id, index = (field_value.strip() for field_value in fields)
        if not uuid:
            raise TelemetryCollectionError(f"serialized GPU identity has no UUID: {text!r}")
        return cls(uuid=uuid, pci_bus_id=pci_bus_id, index=index)


def serialize_gpu_identities(identities: Iterable[GpuIdentity]) -> str:
    """Serialize discovered GPU identities for export to child processes.

    Args:
        identities: Identities discovered in an authoritative device context.

    Returns:
        Comma-separated records consumable by ``EnvGpuIdentityDiscoverer``.
    """
    records = tuple(identity.serialize() for identity in identities)
    assert records, "refusing to serialize an empty GPU identity list"
    return GPU_IDENTITY_RECORD_SEPARATOR.join(records)


def parse_gpu_identities(text: str) -> tuple[GpuIdentity, ...]:
    """Parse a serialized GPU identity list.

    Args:
        text: Value produced by ``serialize_gpu_identities``.

    Returns:
        Parsed identities in their exported order.

    Raises:
        TelemetryCollectionError: When the value holds no usable record.
    """
    records = [record.strip() for record in text.split(GPU_IDENTITY_RECORD_SEPARATOR)]
    identities = tuple(GpuIdentity.parse(record) for record in records if record)
    if not identities:
        raise TelemetryCollectionError(f"serialized GPU identity list is empty: {text!r}")
    return identities


class GpuIdentityDiscoverer(ABC):
    """Interface for discovering GPUs visible in the current process namespace."""

    @abstractmethod
    def discover(self) -> tuple[GpuIdentity, ...]:
        """Return visible GPU identities."""


@dataclass(frozen=True)
class NvidiaSmiGpuIdentityDiscoverer(GpuIdentityDiscoverer):
    """Discover visible GPU UUIDs with ``nvidia-smi``.

    Attributes:
        command: ``nvidia-smi`` invocation returning the identity CSV.
        timeout_s: Probe timeout. This runs in the batch-step supervisor before
            vLLM starts, so a wedged driver must fail the run rather than block
            it until Slurm kills the job at its wall-clock limit.
    """

    command: tuple[str, ...] = (
        "nvidia-smi",
        "--query-gpu=uuid,pci.bus_id,index",
        "--format=csv,noheader,nounits",
    )
    timeout_s: int = GPU_IDENTITY_QUERY_TIMEOUT_S

    def discover(self) -> tuple[GpuIdentity, ...]:
        """Return GPUs visible to this process using ``nvidia-smi``.

        Returns:
            Identities of every GPU in this process's device cgroup.

        Raises:
            TelemetryCollectionError: When the probe cannot run, times out, or
                reports no GPU.
        """
        try:
            completed = subprocess.run(
                list(self.command),
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.SubprocessError as exc:
            raise TelemetryCollectionError(
                f"nvidia-smi GPU UUID discovery did not complete in {self.timeout_s}s"
            ) from exc
        except OSError as exc:
            raise TelemetryCollectionError(
                "failed to run nvidia-smi for GPU UUID discovery"
            ) from exc
        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            raise TelemetryCollectionError(
                "nvidia-smi GPU UUID discovery failed" + (f": {stderr}" if stderr else "")
            )
        identities = parse_nvidia_smi_gpu_identities(completed.stdout)
        if not identities:
            raise TelemetryCollectionError("nvidia-smi GPU UUID discovery returned no GPUs")
        return identities


@dataclass(frozen=True)
class EnvGpuIdentityDiscoverer(GpuIdentityDiscoverer):
    """Read GPU identities exported by the batch-step supervisor.

    A nested ``srun`` step can be silently pruned to a subset of the job's GPUs,
    so ``nvidia-smi`` run inside such a step is not an authoritative device list
    (see ``docs/slurm_nested_srun_gpu_loss.md``). The batch step always holds the
    job's full GRES, so it probes the devices once and exports the result; every
    process below it reads that list instead of re-probing.

    Attributes:
        variable_name: Environment variable holding the serialized identities.
    """

    variable_name: str = SELECTED_GPU_IDENTITIES_ENV_VAR

    def discover(self) -> tuple[GpuIdentity, ...]:
        """Return the GPU identities exported by the batch-step supervisor.

        Returns:
            Identities parsed from the exported environment variable.

        Raises:
            TelemetryCollectionError: When the variable is unset or malformed.
        """
        raw_value = os.getenv(self.variable_name, "")
        if not raw_value.strip():
            raise TelemetryCollectionError(
                f"{self.variable_name} is not set; the batch supervisor must export "
                "the job's GPU identities before starting telemetry consumers"
            )
        return parse_gpu_identities(raw_value)


def default_gpu_identity_discoverer() -> GpuIdentityDiscoverer:
    """Return the discovery strategy appropriate to the current context.

    The batch-exported list wins whenever it is present, because a process below
    the batch step may sit in a GPU-pruned ``srun`` step. ``nvidia-smi`` remains
    the fallback for standalone use, where this process is the only context there
    is.

    The fallback is unreachable under ``run_supervised``, which always exports the
    list. Reaching it means running outside the supervisor, and that is also where
    ``SWEEP_TENSOR_PARALLEL_SIZE`` is typically unset, which makes
    ``validate_selected_gpu_uuid_count`` a no-op: an unsupervised probe in a pruned
    step would then under-measure without complaint. The fallback therefore
    announces itself, so a future regression that starts a scraper outside the
    supervisor is visible in the scraper log rather than silent.

    Returns:
        Environment-backed discoverer when the export exists, else ``nvidia-smi``.
    """
    # Presence, not truthiness: a blank export is a broken handoff, and
    # EnvGpuIdentityDiscoverer raises on it. Falling back there would silently
    # restore the re-probe this indirection exists to remove.
    if os.getenv(SELECTED_GPU_IDENTITIES_ENV_VAR) is not None:
        return EnvGpuIdentityDiscoverer()
    print(
        f"[WARN] {SELECTED_GPU_IDENTITIES_ENV_VAR} is unset; probing GPUs with nvidia-smi. "
        "Outside the batch-step supervisor this probe may see a pruned GPU subset.",
        flush=True,
    )
    return NvidiaSmiGpuIdentityDiscoverer()


@dataclass(frozen=True)
class DcgmMetric:
    """One parsed DCGM Prometheus metric sample."""

    name: str
    key: str
    labels: dict[str, str]
    value: float

    @property
    def uuid(self) -> str | None:
        """Return the DCGM UUID label."""
        return self.labels.get("UUID")


@dataclass(frozen=True)
class DcgmMetricValues:
    """Typed values for one complete selected-GPU DCGM sample.

    Attributes:
        values: One value per ``DCGM_METRIC_SPECS`` entry, in spec order; ``None``
            only for an unavailable optional metric.
    """

    values: tuple[float | None, ...]

    def __post_init__(self) -> None:
        """Reject malformed required values at the collection boundary."""
        assert len(self.values) == len(DCGM_METRIC_SPECS), (
            f"expected {len(DCGM_METRIC_SPECS)} DCGM values, got {len(self.values)}"
        )
        bad_fields = invalid_required_dcgm_metric_value_fields(self.value)
        if bad_fields:
            raise TelemetryCollectionError(
                "invalid or unavailable required selected-GPU DCGM metrics: "
                + ", ".join(bad_fields)
            )
        bad_optional = tuple(
            key
            for key in DCGM_OPTIONAL_METRIC_KEYS
            if self.value(key) is not None and not is_valid_dcgm_metric_value(key, self.value(key))
        )
        if bad_optional:
            raise TelemetryCollectionError(
                "optional selected-GPU DCGM metrics must be valid or None: "
                + ", ".join(bad_optional)
            )

    def value(self, key: str) -> float | None:
        """Return the value of metric ``key``."""
        assert key in DCGM_METRIC_SPECS_BY_KEY, f"unknown DCGM metric key: {key}"
        return self.values[GPU_METRIC_VALUE_COLUMNS.index(key)]

    def required(self, key: str) -> float:
        """Return the value of required metric ``key``, which is never ``None``."""
        assert key in DCGM_REQUIRED_METRIC_KEYS, f"DCGM metric is not required: {key}"
        value = self.value(key)
        assert value is not None, f"required DCGM metric {key} has no value"
        return value

    @classmethod
    def from_mapping(cls, values: Mapping[str, float | None]) -> DcgmMetricValues:
        """Build values from a key mapping; absent optional keys become ``None``."""
        unknown = sorted(set(values) - set(GPU_METRIC_VALUE_COLUMNS))
        assert not unknown, f"unknown DCGM metric keys: {unknown}"
        return cls(
            values=tuple(
                None if values.get(key) is None else float(values[key])  # type: ignore[arg-type]
                for key in GPU_METRIC_VALUE_COLUMNS
            )
        )

    @classmethod
    def from_metrics(cls, metrics: Mapping[str, DcgmMetric]) -> DcgmMetricValues:
        """Build typed values from a complete internal-key metric mapping."""
        return cls.from_mapping(
            {
                **{key: metrics[key].value for key in DCGM_REQUIRED_METRIC_KEYS},
                **{key: optional_dcgm_metric_value(metrics, key) for key in DCGM_OPTIONAL_METRIC_KEYS},
            }
        )

    def ordered_values(self) -> tuple[float | None, ...]:
        """Return values in the public long-CSV metric order."""
        return self.values


@dataclass(frozen=True)
class SelectedGpuMetrics:
    """Required DCGM metrics for one selected GPU."""

    gpu: str
    uuid: str
    pci_bus_id: str
    device: str
    values: DcgmMetricValues

    def row(self, timestamp: str) -> tuple[object, ...]:
        """Return this sample as a long-format CSV row."""
        return (
            timestamp,
            self.gpu,
            self.uuid,
            self.pci_bus_id,
            self.device,
            *self.values.ordered_values(),
        )


@dataclass(frozen=True)
class SelectedGpuMetricsBatch:
    """Selected DCGM metrics from one scrape."""

    samples: tuple[SelectedGpuMetrics, ...]
    missing: tuple[str, ...]
    ignored_uuids: tuple[str, ...]

    def aggregate(self) -> dict[str, float]:
        """Return one aggregate sample over selected GPUs."""
        if not self.samples:
            return {}
        def column(key: str) -> list[float]:
            return [sample.values.required(key) for sample in self.samples]

        return {
            "gpu_util": sum(column("gpu_util")) / len(self.samples),
            "fb_used": sum(column("fb_used")),
            "fb_free": sum(column("fb_free")),
            "temperature": max(column("temperature")),
            "power_usage": sum(column("power_usage")),
            "energy_consumption": sum(column("energy_consumption")),
        }


@dataclass(frozen=True)
class DcgmPrometheusParser:
    """Parse DCGM Prometheus text exposition.

    Attributes:
        field_names: Metric key -> exact DCGM field name to keep. Matching is on
            the full sample name, so a field whose name prefixes another's (e.g.
            ``DCGM_FI_DEV_FB_USED`` and ``DCGM_FI_DEV_FB_USED_PERCENT``) can never
            shadow it.
    """

    field_names: Mapping[str, str]
    keys: Mapping[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Reject a mapping that would make two keys share one field; index by field."""
        assert len(set(self.field_names.values())) == len(self.field_names), (
            "DCGM parser field names must be unique"
        )
        keys = {field_name: key for key, field_name in self.field_names.items()}
        object.__setattr__(self, "keys", keys)

    def parse(self, text: str) -> tuple[DcgmMetric, ...]:
        """Return supported DCGM metrics parsed from Prometheus text."""
        parsed = (self.parse_line(line) for line in text.splitlines())
        return tuple(metric for metric in parsed if metric is not None)

    def parse_line(self, line: str) -> DcgmMetric | None:
        """Parse one supported DCGM metric line.

        Args:
            line: One exposition line.

        Returns:
            The parsed sample, or ``None`` for comments, unsupported fields, and
            unparsable optional samples. An unparsable required sample raises.
        """
        stripped = line.strip()
        if not stripped.startswith("DCGM_FI_"):
            return None
        key = self.keys.get(re.split(r"[{\s]", stripped, maxsplit=1)[0])
        if key is None:
            return None
        try:
            name, labels, value = parse_prometheus_sample(stripped)
        except (AssertionError, ValueError):
            if key in DCGM_OPTIONAL_METRIC_KEYS:
                return None
            raise
        return DcgmMetric(name=name, key=key, labels=labels, value=value)


@dataclass
class SelectedGpuTelemetryReader:
    """Filter DCGM metrics to the UUIDs visible to this run."""

    selected_uuids: tuple[str, ...]
    parser: DcgmPrometheusParser
    warned_ignored_uuids: set[str]

    def read_text(self, text: str) -> SelectedGpuMetricsBatch:
        """Parse one DCGM text response and retain only selected GPU UUIDs."""
        selected = set(self.selected_uuids)
        by_uuid: dict[str, dict[str, DcgmMetric]] = {uuid: {} for uuid in self.selected_uuids}
        ignored_uuids: set[str] = set()
        for metric in self.parser.parse(text):
            uuid = metric.uuid
            if uuid is None:
                continue
            if uuid not in selected:
                ignored_uuids.add(uuid)
                continue
            by_uuid[uuid][metric.key] = metric

        missing = tuple(
            f"{uuid}:{key}"
            for uuid in self.selected_uuids
            for key in DCGM_REQUIRED_METRIC_KEYS
            if key not in by_uuid[uuid]
        )
        samples = tuple(
            selected_gpu_metrics_from_uuid(uuid=uuid, metrics=metrics)
            for uuid, metrics in by_uuid.items()
            if all(key in metrics for key in DCGM_REQUIRED_METRIC_KEYS)
        )
        return SelectedGpuMetricsBatch(
            samples=samples,
            missing=missing,
            ignored_uuids=tuple(sorted(ignored_uuids)),
        )

    def new_ignored_uuids(self, ignored_uuids: Iterable[str]) -> tuple[str, ...]:
        """Return ignored UUIDs that have not been reported before."""
        fresh = tuple(sorted(set(ignored_uuids) - self.warned_ignored_uuids))
        self.warned_ignored_uuids.update(fresh)
        return fresh


def parse_nvidia_smi_gpu_identities(output: str) -> tuple[GpuIdentity, ...]:
    """Parse ``nvidia-smi`` UUID, PCI bus id, and index CSV output."""
    identities: list[GpuIdentity] = []
    for row in csv.reader(output.splitlines()):
        if not row:
            continue
        assert len(row) == 3, f"unexpected nvidia-smi GPU identity row: {row!r}"
        uuid, pci_bus_id, index = (value.strip() for value in row)
        if not uuid:
            continue
        identities.append(GpuIdentity(uuid=uuid, pci_bus_id=pci_bus_id, index=index))
    return tuple(identities)


def discover_selected_gpu_uuids(
    discoverer: GpuIdentityDiscoverer | None = None,
) -> tuple[str, ...]:
    """Return selected UUIDs from visible GPU discovery.

    Args:
        discoverer: Explicit discovery strategy; defaults to
            ``default_gpu_identity_discoverer()``.

    Returns:
        Selected GPU UUIDs, validated against the configured tensor parallel size.
    """
    identities = (discoverer or default_gpu_identity_discoverer()).discover()
    if not identities:
        raise TelemetryCollectionError("GPU identity discovery returned no GPUs")
    uuids = tuple(identity.uuid for identity in identities)
    validate_selected_gpu_uuid_count(uuids)
    return uuids


def validate_selected_gpu_uuid_count(uuids: tuple[str, ...]) -> None:
    """Validate selected UUID count against tensor parallel size when available."""
    if len(set(uuids)) != len(uuids):
        raise TelemetryCollectionError("selected GPU UUID discovery returned duplicate UUIDs")
    expected_value = os.getenv("SWEEP_TENSOR_PARALLEL_SIZE")
    if not expected_value:
        return
    try:
        expected_count = int(expected_value)
    except ValueError as exc:
        raise TelemetryCollectionError(
            f"SWEEP_TENSOR_PARALLEL_SIZE must be an integer: {expected_value!r}"
        ) from exc
    if len(uuids) != expected_count:
        raise TelemetryCollectionError(
            "selected GPU UUID count does not match SWEEP_TENSOR_PARALLEL_SIZE: "
            f"{len(uuids)} != {expected_count}"
        )


def default_dcgm_parser() -> DcgmPrometheusParser:
    """Return the standard parser for required and optional DCGM metrics."""
    return DcgmPrometheusParser(field_names=DCGM_METRIC_FIELD_NAMES)


def selected_gpu_metrics_from_uuid(
    *,
    uuid: str,
    metrics: dict[str, DcgmMetric],
) -> SelectedGpuMetrics:
    """Build one selected GPU metric record from available metric lines."""
    first_metric = next(iter(metrics.values()))
    return SelectedGpuMetrics(
        gpu=first_metric.labels.get("gpu", ""),
        uuid=uuid,
        pci_bus_id=first_metric.labels.get("pci_bus_id", ""),
        device=first_metric.labels.get("device", ""),
        values=DcgmMetricValues.from_metrics(metrics),
    )


def parse_prometheus_sample(line: str) -> tuple[str, dict[str, str], float]:
    """Parse a Prometheus sample line into name, labels, and value."""
    metric_part, raw_value = line.rsplit(None, 1)
    value = float(raw_value.strip())
    if "{" not in metric_part:
        return metric_part, {}, value
    name, raw_labels = metric_part.split("{", 1)
    assert raw_labels.endswith("}"), f"unexpected Prometheus label block: {line!r}"
    return name, parse_prometheus_labels(raw_labels[:-1]), value


def parse_prometheus_labels(raw_labels: str) -> dict[str, str]:
    """Parse Prometheus labels from the inside of a ``{...}`` block."""
    labels: dict[str, str] = {}
    pattern = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')
    for match in pattern.finditer(raw_labels):
        labels[match.group(1)] = bytes(match.group(2), "utf-8").decode("unicode_escape")
    return labels


def read_selected_energy_joules(
    *,
    energy_url: str | None,
    request_get: Callable[..., object] = requests.get,
    timeout: float = 1.0,
    discoverer: GpuIdentityDiscoverer | None = None,
) -> float:
    """Read cumulative energy summed over GPUs visible to this run."""
    if not energy_url:
        return 0.0
    try:
        response = request_get(energy_url, timeout=timeout)
    except requests.exceptions.Timeout as exc:
        raise TelemetryCollectionError("timed out reading DCGM energy metric") from exc
    selected_uuids = discover_selected_gpu_uuids(discoverer)
    parser = DcgmPrometheusParser(field_names={"energy_consumption": DCGM_ENERGY_METRIC_NAME})
    energy_by_uuid: dict[str, float] = {}
    selected = set(selected_uuids)
    for metric in parser.parse(response.text):
        if metric.uuid in selected:
            energy_by_uuid[metric.uuid] = metric.value
    missing_uuids = tuple(uuid for uuid in selected_uuids if uuid not in energy_by_uuid)
    if missing_uuids:
        raise TelemetryCollectionError(
            "required selected-GPU DCGM energy metric missing for UUID(s): "
            + ", ".join(missing_uuids)
        )
    return sum(energy_by_uuid.values()) / 1000.0


def gpu_metrics_csv_schema(columns: Iterable[str]) -> GpuMetricsCsvSchema:
    """Return the schema whose column set matches a ``gpu_metrics.csv`` header.

    Args:
        columns: Header of the file.

    Returns:
        The single readable schema with exactly these columns.

    Raises:
        RuntimeError: When the header matches no readable schema, e.g. the
            six-metric layout of schema 1 or a partially written newer one.
    """
    header = set(columns)
    for schema in GPU_METRICS_SCHEMAS:
        if header == set(schema.columns):
            return schema
    oldest = GPU_METRICS_SCHEMAS[0]
    missing = tuple(column for column in oldest.columns if column not in header)
    detail = (
        "lacks required long-format columns: " + ", ".join(missing)
        if missing
        else "has columns of no known schema: " + ", ".join(sorted(header))
    )
    raise RuntimeError(f"metrics CSV {detail}")


def read_gpu_metrics_csv_schema(path: str | Path) -> GpuMetricsCsvSchema:
    """Return the schema of a ``gpu_metrics.csv`` file from its header alone."""
    return gpu_metrics_csv_schema(pd.read_csv(path, nrows=0).columns)


def read_gpu_metrics_long_csv(path: str | Path) -> pd.DataFrame:
    """Read the long per-GPU metrics CSV and validate its schema.

    Files of an older readable schema are accepted: columns they predate are
    added as NaN, so callers always see ``GPU_METRICS_LONG_COLUMNS``. Required
    values are validated only for the metrics the file's schema carries.
    """
    df = pd.read_csv(path)
    schema = gpu_metrics_csv_schema(df.columns)
    for column in GPU_METRIC_VALUE_COLUMNS:
        df[column] = (
            pd.to_numeric(df[column], errors="coerce") if schema.has(column) else float("nan")
        )
    for column in DCGM_OPTIONAL_METRIC_KEYS:
        valid = df[column].map(
            lambda value, field_name=column: is_valid_dcgm_metric_value(field_name, value)
        )
        df.loc[~valid, column] = float("nan")
    bad_columns = tuple(
        column
        for column in DCGM_REQUIRED_METRIC_KEYS
        if schema.has(column)
        and not df[column]
        .map(lambda value, field_name=column: is_valid_dcgm_metric_value(field_name, value))
        .all()
    )
    if bad_columns:
        raise RuntimeError(
            "metrics CSV contains invalid or unavailable required numeric values: "
            + ", ".join(bad_columns)
        )
    return df[list(GPU_METRICS_LONG_COLUMNS)]


def aggregate_gpu_metrics_by_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate long per-GPU metrics to one row per timestamp."""
    if df.empty:
        return df.copy()
    df = df.copy()
    for column in GPU_METRIC_AGGREGATIONS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    bad_columns = tuple(
        column
        for column in GPU_METRIC_AGGREGATIONS
        if df[column].isna().any()
        or not df[column].map(lambda value: math.isfinite(float(value))).all()
    )
    if bad_columns:
        raise RuntimeError(
            "metrics CSV contains non-finite required numeric values: " + ", ".join(bad_columns)
        )
    aggregated = (
        df.groupby("timestamp", sort=False, dropna=False).agg(GPU_METRIC_AGGREGATIONS).reset_index()
    )
    return aggregated
