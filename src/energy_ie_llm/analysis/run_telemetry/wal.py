"""Decode the Prometheus write-ahead log that each run's monitoring stack leaves behind.

Runs are killed before Prometheus compacts its head block, so every sample scraped
from vLLM lives only in ``<run>/monitoring/prometheus/wal``. The WAL is therefore the
primary source for the series the 1 s CSV scraper does not collect (preemptions, KV
capacity, iteration tokens); the vLLM text log is a fallback and, for preemptions, an
empirically unreliable one (v0.26.0 never printed a ``Preemptions:`` line for runs whose
WAL records thousands of them).

Decoding is pure Python — no ``promtool`` and no Prometheus container — and covers the
two record kinds a scrape-only WAL contains: series definitions and float samples. Other
record kinds (histograms, exemplars, metadata, tombstones, mmap markers) are skipped: a
scrape-only, never-compacted WAL of float gauges and counters contains none of them.

Known limitation: the per-record CRC32-Castagnoli checksum is not verified, because the
standard library has no crc32c. Corruption is instead caught structurally — a record whose
declared length overruns the segment, an unclosed fragment chain or a non-zero tail counts
the segment as torn, and every reader of the output sees that in ``wal_truncated``.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# Page framing of a WAL segment (``tsdb/wlog``).
PAGE_SIZE = 32 * 1024
HEADER_SIZE = 7
PAGE_TERM = 0
PAGE_FULL = 1
PAGE_FIRST = 2
PAGE_MIDDLE = 3
PAGE_LAST = 4
PAGE_KINDS = (PAGE_FULL, PAGE_FIRST, PAGE_MIDDLE, PAGE_LAST)
PAGE_KIND_MASK = 0x07
FLAG_SNAPPY = 8
FLAG_ZSTD = 16

# Record kinds inside an assembled record (``tsdb/record``).
RECORD_SERIES = 1
RECORD_SAMPLES = 2


def decode_snappy_block(source: bytes) -> bytes:
    """Decode one raw snappy block (the block format, without stream framing).

    Args:
        source: Compressed block, prefixed by its uncompressed length as a uvarint.

    Returns:
        The uncompressed bytes.
    """
    expected_length, offset = read_uvarint(source, 0)
    out = bytearray()
    while offset < len(source):
        tag = source[offset]
        offset += 1
        element = tag & 0x03
        # Element type 0 is a literal run; 1-3 are back-references of growing offset width.
        if element == 0:
            length = tag >> 2
            if length >= 60:
                extra = length - 59
                length = int.from_bytes(source[offset : offset + extra], "little")
                offset += extra
            length += 1
            out += source[offset : offset + length]
            offset += length
            continue
        length, copy_offset, offset = _read_copy(source, offset, tag, element)
        assert copy_offset > 0, "snappy copy with a zero offset is malformed"
        start = len(out) - copy_offset
        assert start >= 0, "snappy copy reaches before the start of the output"
        # Overlapping copies are legal, so the bytes must be appended one at a time.
        for index in range(length):
            out.append(out[start + index])
    assert len(out) == expected_length, f"snappy length mismatch: {len(out)} != {expected_length}"
    return bytes(out)


def _read_copy(source: bytes, offset: int, tag: int, element: int) -> tuple[int, int, int]:
    """Return ``(length, copy_offset, next_offset)`` of one snappy back-reference."""
    if element == 1:
        return 4 + ((tag >> 2) & 0x07), ((tag >> 5) << 8) | source[offset], offset + 1
    if element == 2:
        return (tag >> 2) + 1, int.from_bytes(source[offset : offset + 2], "little"), offset + 2
    return (tag >> 2) + 1, int.from_bytes(source[offset : offset + 4], "little"), offset + 4


def read_uvarint(buffer: bytes, offset: int) -> tuple[int, int]:
    """Read an unsigned varint and return ``(value, next_offset)``."""
    value, shift = 0, 0
    while True:
        byte = buffer[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, offset


def read_varint(buffer: bytes, offset: int) -> tuple[int, int]:
    """Read a zig-zag encoded signed varint and return ``(value, next_offset)``."""
    unsigned, offset = read_uvarint(buffer, offset)
    return (unsigned >> 1) ^ -(unsigned & 1), offset


@dataclass(frozen=True)
class Sample:
    """One scraped value of one series.

    Attributes:
        timestamp: Scrape time, as naive local time matching the run's CSV artifacts.
        value: Sample value; Prometheus staleness markers arrive as NaN.
    """

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WalSeries:
    """One WAL series: its label set and the samples recorded for it."""

    labels: Mapping[str, str]
    samples: tuple[Sample, ...]

    @property
    def name(self) -> str:
        """Metric name of the series."""
        return self.labels["__name__"]


@dataclass(frozen=True)
class WalData:
    """Every series of one run's WAL, with the completeness evidence of the read."""

    series: tuple[WalSeries, ...]
    segments_read: int
    truncated_segments: int
    unknown_records: int

    def named(self, metric: str) -> tuple[WalSeries, ...]:
        """Return every series carrying ``metric`` as its metric name."""
        return tuple(series for series in self.series if series.labels.get("__name__") == metric)

    def single(self, metric: str) -> WalSeries | None:
        """Return the only series named ``metric``, or ``None`` when it was never scraped.

        Raises:
            AssertionError: If the metric was scraped under more than one label set, which
                would make a single-engine reading of it ambiguous.
        """
        matches = self.named(metric)
        assert len(matches) <= 1, f"{metric} has {len(matches)} label sets; expected at most one"
        return matches[0] if matches else None


@dataclass(frozen=True)
class SegmentRead:
    """The assembled records of one WAL, with the completeness evidence of the read."""

    records: tuple[bytes, ...]
    segments_read: int
    truncated_segments: int


class WalSegmentReader:
    """Assemble WAL records from the page-framed segments of one Prometheus data directory."""

    def __init__(self, wal_dir: Path) -> None:
        """Bind the reader to ``<run>/monitoring/prometheus/wal``."""
        assert wal_dir.is_dir(), f"WAL directory not found: {wal_dir}"
        self._wal_dir = wal_dir

    def segments(self) -> tuple[Path, ...]:
        """Return checkpoint segments first, then live segments, both in write order."""
        checkpoints = sorted(
            path
            for path in self._wal_dir.glob("checkpoint.*")
            # A crashed checkpoint leaves "checkpoint.NNNNNNNN.tmp" behind; it duplicates live records.
            if path.is_dir() and re.fullmatch(r"checkpoint\.\d+", path.name)
        )
        files = [segment for checkpoint in checkpoints for segment in _numeric_files(checkpoint)]
        files.extend(_numeric_files(self._wal_dir))
        return tuple(files)

    def read(self) -> SegmentRead:
        """Read every segment once and return its records together with the torn-segment count."""
        segments = self.segments()
        records: list[bytes] = []
        torn = 0
        for segment in segments:
            segment_records, segment_torn = self._segment_records(segment)
            records.extend(segment_records)
            torn += segment_torn
        return SegmentRead(records=tuple(records), segments_read=len(segments), truncated_segments=torn)

    def _segment_records(self, segment: Path) -> tuple[list[bytes], int]:
        """Return the assembled records of one segment and whether its tail was torn."""
        blob = segment.read_bytes()
        records: list[bytes] = []
        offset = 0
        fragments = bytearray()
        flags = 0
        while offset + HEADER_SIZE <= len(blob):
            page_remainder = PAGE_SIZE - (offset % PAGE_SIZE)
            # A page is zero-padded once the next record no longer fits into it.
            if page_remainder < HEADER_SIZE or blob[offset] == PAGE_TERM:
                offset += page_remainder
                continue
            page_type = blob[offset]
            assert page_type & PAGE_KIND_MASK in PAGE_KINDS, f"unknown WAL page type {page_type} in {segment}"
            length = struct.unpack(">H", blob[offset + 1 : offset + 3])[0]
            body = blob[offset + HEADER_SIZE : offset + HEADER_SIZE + length]
            if len(body) < length:
                # The run was killed mid-write: the trailing record is unusable.
                return records, 1
            offset += HEADER_SIZE + length
            flags |= page_type & (FLAG_SNAPPY | FLAG_ZSTD)
            fragments += body
            if page_type & PAGE_KIND_MASK not in (PAGE_FULL, PAGE_LAST):
                continue
            assert not flags & FLAG_ZSTD, f"zstd-compressed WAL is not supported: {segment}"
            try:
                records.append(decode_snappy_block(bytes(fragments)) if flags & FLAG_SNAPPY else bytes(fragments))
            except (AssertionError, IndexError):
                # The CRC is unverified, so a malformed block is the only corruption signal.
                return records, 1
            fragments, flags = bytearray(), 0
        # A record header cut in half, or fragments never closed by a last page, is a torn tail too.
        return records, int(bool(fragments) or _unpadded_tail(blob, offset))


def _unpadded_tail(blob: bytes, offset: int) -> bool:
    """Return whether the bytes left after the last readable record are more than page padding."""
    return blob[offset:] != bytes(len(blob) - offset)


def _numeric_files(directory: Path) -> list[Path]:
    """Return the numerically named segment files of ``directory``, in write order."""
    return sorted((path for path in directory.iterdir() if path.is_file() and path.name.isdigit()), key=lambda p: int(p.name))


def read_wal(wal_dir: Path, metrics: Sequence[str] | None = None) -> WalData:
    """Read one run's WAL into series, optionally keeping only the metrics of interest.

    Args:
        wal_dir: ``<run>/monitoring/prometheus/wal``.
        metrics: Metric names to keep; ``None`` keeps every series.

    Returns:
        The decoded series, with the number of segments read and torn.
    """
    read = WalSegmentReader(wal_dir).read()
    labels_by_ref: dict[int, Mapping[str, str]] = {}
    samples_by_ref: dict[int, list[Sample]] = {}
    wanted = None if metrics is None else set(metrics)
    unknown = 0
    for record in read.records:
        kind = record[0]
        if kind == RECORD_SERIES:
            _read_series_record(record, labels_by_ref, wanted)
        elif kind == RECORD_SAMPLES:
            _read_samples_record(record, labels_by_ref, samples_by_ref)
        else:
            # Histogram, exemplar, metadata, tombstone and mmap-marker records; none of
            # them occurs in this deployment, so a non-zero count is a configuration change.
            unknown += 1
    return WalData(
        series=_merge_by_label_set(labels_by_ref, samples_by_ref),
        segments_read=read.segments_read,
        truncated_segments=read.truncated_segments,
        unknown_records=unknown,
    )


def _merge_by_label_set(
    labels_by_ref: Mapping[int, Mapping[str, str]],
    samples_by_ref: Mapping[int, list[Sample]],
) -> tuple[WalSeries, ...]:
    """Pool the samples of refs that share a label set, in timestamp order.

    References are never reused, but one logical series can still own several of them in
    a single read — after a head truncation drops a stale series that later reappears, or
    when a stray checkpoint is read alongside the live segments.
    """
    pooled: dict[tuple[tuple[str, str], ...], list[Sample]] = {}
    for ref, labels in labels_by_ref.items():
        key = tuple(sorted(labels.items()))
        pooled.setdefault(key, []).extend(samples_by_ref.get(ref, ()))
    return tuple(
        WalSeries(labels=dict(key), samples=tuple(sorted(samples, key=lambda sample: sample.timestamp)))
        for key, samples in sorted(pooled.items())
    )


def _read_series_record(record: bytes, labels_by_ref: dict[int, Mapping[str, str]], wanted: set[str] | None) -> None:
    """Add the series definitions of one record to ``labels_by_ref``."""
    offset = 1
    while offset < len(record):
        ref = struct.unpack(">Q", record[offset : offset + 8])[0]
        offset += 8
        count, offset = read_uvarint(record, offset)
        labels: dict[str, str] = {}
        for _ in range(count):
            name, offset = _read_string(record, offset)
            value, offset = _read_string(record, offset)
            labels[name] = value
        if wanted is None or labels.get("__name__") in wanted:
            labels_by_ref[ref] = labels


def _read_string(record: bytes, offset: int) -> tuple[str, int]:
    """Read one length-prefixed UTF-8 string and return ``(value, next_offset)``."""
    length, offset = read_uvarint(record, offset)
    return record[offset : offset + length].decode("utf-8"), offset + length


def _read_samples_record(
    record: bytes,
    labels_by_ref: Mapping[int, Mapping[str, str]],
    samples_by_ref: dict[int, list[Sample]],
) -> None:
    """Add the samples of one record to ``samples_by_ref``, skipping unwanted series."""
    if len(record) <= 1:
        return
    offset = 1
    base_ref = struct.unpack(">Q", record[offset : offset + 8])[0]
    base_time = struct.unpack(">q", record[offset + 8 : offset + 16])[0]
    offset += 16
    while offset < len(record):
        ref_delta, offset = read_varint(record, offset)
        time_delta, offset = read_varint(record, offset)
        value = struct.unpack(">d", record[offset : offset + 8])[0]
        offset += 8
        ref = base_ref + ref_delta
        if ref not in labels_by_ref:
            continue
        # Prometheus stores UTC milliseconds; the run's CSV artifacts use naive local time.
        timestamp = datetime.fromtimestamp((base_time + time_delta) / 1000.0)
        samples_by_ref.setdefault(ref, []).append(Sample(timestamp=timestamp, value=value))
