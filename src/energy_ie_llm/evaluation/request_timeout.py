"""HTTP timeouts of evaluator requests to the vLLM server.

Requests are non-streaming, so the socket stays silent until a completion is done and
``sock_read`` bounds the whole time one request may wait, queue, and generate. 900 s
covers every answer-only run. A thinking run can exceed it legitimately: in R0 Qwen3.5
RE kept the KV cache at 99 % with 1223 preemptions in 15 minutes, and requests still
queued after 900 s aborted the run three times. The workflow therefore passes the job's
time limit for thinking runs, where Slurm's wall time remains the bound.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from aiohttp import ClientTimeout

# Read timeout every evaluator used before the setting existed.
DEFAULT_READ_TIMEOUT_S = 900
# Connect timeout, unchanged: the server is up before any request is sent.
CONNECT_TIMEOUT_S = 30


@dataclass(frozen=True)
class RequestTimeout:
    """Socket timeouts of one evaluator run's requests."""

    read_s: int = DEFAULT_READ_TIMEOUT_S

    def __post_init__(self) -> None:
        """Reject a timeout that would abort every request."""
        assert self.read_s > 0, f"request read timeout must be positive: {self.read_s}"

    def client_timeout(self) -> ClientTimeout:
        """Return the aiohttp timeout of the run's client session."""
        return ClientTimeout(total=None, sock_connect=CONNECT_TIMEOUT_S, sock_read=self.read_s)


def add_request_timeout_args(parser: argparse.ArgumentParser) -> None:
    """Register the evaluator CLI flag that sets the request read timeout."""
    parser.add_argument(
        "--request-read-timeout-s",
        type=int,
        default=DEFAULT_READ_TIMEOUT_S,
        help="Seconds one non-streaming request may wait for its completion.",
    )


def request_timeout_from_args(args: argparse.Namespace) -> RequestTimeout:
    """Build the request timeout selected on an evaluator command line."""
    return RequestTimeout(read_s=args.request_read_timeout_s)
