"""When evaluator request payloads are built relative to the measured energy window.

``process_and_measure`` in every evaluator reads GPU energy and vLLM counters,
sends one request group, and reads them again. Whatever the client does between
those reads is inside the window. Rendering a prompt per request there made
small-model, high-request-rate cells client-bound (work item 15): the GPU was
loaded but idle while the single asyncio thread rendered the next prompt.

A :class:`RequestGroupDispatchStrategy` separates *preparing* a request group
(called before the window opens) from *sending* it (inside the window):

- :class:`PrebuiltPayloadDispatch` renders and serializes every payload in
  ``prepare``, so the window covers only HTTP send/receive.
- :class:`PerRequestPayloadDispatch` defers rendering to the moment each
  request is sent. This is the original client protocol (the one behind the
  published baselines in ``deprecated/``), kept for the legacy ``current``
  prompting strategy so its measurements stay comparable with them.

The protocol a run used is recorded as ``client_protocol`` in
``server_config.json`` and the ``run_config.json`` snapshot; aggregation refuses
to pool repetitions measured under different protocols.
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

# Original client: each request renders its prompt inside the energy window.
PER_REQUEST_RENDER_PROTOCOL = "per_request_render"
# Every payload of a group is rendered and serialized before the window opens.
PREBUILT_PAYLOAD_PROTOCOL = "prebuilt_payloads_v1"
# Value implied for repetitions recorded before the protocol was tracked.
LEGACY_CLIENT_PROTOCOL = PER_REQUEST_RENDER_PROTOCOL

# Prompting strategy name -> client protocol. Only the Jinja path is prebuilt;
# the legacy ``current`` path keeps its original per-request behaviour.
_CLIENT_PROTOCOL_BY_PROMPTING_STRATEGY: Mapping[str, str] = MappingProxyType(
    {
        "current": PER_REQUEST_RENDER_PROTOCOL,
        "jinja": PREBUILT_PAYLOAD_PROTOCOL,
    }
)

# Header aiohttp sets for ``json=``; repeated because the body is sent as ``data=``.
JSON_HEADERS: Mapping[str, str] = MappingProxyType({"Content-Type": "application/json"})

PayloadFactory = Callable[[], dict[str, Any]]
# Rewrites one built payload before it is serialized (e.g. the run's generation policy).
PayloadTransform = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class PreparedRequest:
    """One request payload and the exact bytes sent for it.

    ``body`` is ``json.dumps(payload).encode("utf-8")``, which is byte-identical
    to what aiohttp sends for ``session.post(url, json=payload)``; ``payload``
    is kept for error messages only.
    """

    payload: Mapping[str, Any]
    body: bytes

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PreparedRequest:
        """Serialize one payload the way aiohttp's default ``JsonPayload`` does.

        Args:
            payload: OpenAI-compatible request payload.

        Returns:
            Prepared request carrying the payload and its serialized body.
        """
        assert isinstance(payload, dict) and payload, "request payload must be a non-empty mapping"
        # Read-only view: the body is fixed now, so the payload must not drift from it.
        return cls(payload=MappingProxyType(payload), body=json.dumps(payload).encode("utf-8"))

    @property
    def headers(self) -> Mapping[str, str]:
        """Return the headers that declare ``body`` as JSON."""
        return JSON_HEADERS


RequestThunk = Callable[[], PreparedRequest]


@dataclass(frozen=True)
class PreparedRequestGroup:
    """A request group ready to send, in dataset order.

    Each entry yields its :class:`PreparedRequest` when called: an already
    serialized request for the prebuilt protocol, or a deferred render for the
    per-request protocol.
    """

    client_protocol: str
    requests: tuple[RequestThunk, ...]

    def __len__(self) -> int:
        """Return the number of requests in the group."""
        return len(self.requests)


class RequestGroupDispatchStrategy(ABC):
    """Decide which part of building a request group happens before the energy window."""

    @property
    @abstractmethod
    def client_protocol(self) -> str:
        """Return the stable protocol identifier recorded with each run."""

    @abstractmethod
    def prepare(self, factories: Sequence[PayloadFactory]) -> PreparedRequestGroup:
        """Prepare one request group; called before the energy window opens.

        Args:
            factories: One payload builder per request, in dataset order.

        Returns:
            Request group to hand to :func:`send_request_group`.
        """


@dataclass(frozen=True)
class PrebuiltPayloadDispatch(RequestGroupDispatchStrategy):
    """Render and serialize every payload before the energy window opens."""

    @property
    def client_protocol(self) -> str:
        """Return the prebuilt-payload protocol identifier."""
        return PREBUILT_PAYLOAD_PROTOCOL

    def prepare(self, factories: Sequence[PayloadFactory]) -> PreparedRequestGroup:
        """Build every request now; a render error aborts before any request is sent."""
        prepared = tuple(PreparedRequest.from_payload(factory()) for factory in factories)
        return PreparedRequestGroup(
            client_protocol=self.client_protocol,
            requests=tuple(_constant(request) for request in prepared),
        )


@dataclass(frozen=True)
class PerRequestPayloadDispatch(RequestGroupDispatchStrategy):
    """Render each payload when its request is sent (original client behaviour)."""

    @property
    def client_protocol(self) -> str:
        """Return the per-request-render protocol identifier."""
        return PER_REQUEST_RENDER_PROTOCOL

    def prepare(self, factories: Sequence[PayloadFactory]) -> PreparedRequestGroup:
        """Defer every render to send time, inside the energy window."""
        return PreparedRequestGroup(
            client_protocol=self.client_protocol,
            requests=tuple(_deferred(factory) for factory in factories),
        )


@dataclass(frozen=True)
class TransformedPayloadDispatch(RequestGroupDispatchStrategy):
    """Rewrite every payload with one transform, then prepare it as ``inner`` does.

    The transform runs where the payload is built, so the protocol (and whether that
    work falls inside the energy window) is ``inner``'s.
    """

    inner: RequestGroupDispatchStrategy
    transform: PayloadTransform

    @property
    def client_protocol(self) -> str:
        """Return the wrapped strategy's protocol identifier."""
        return self.inner.client_protocol

    def prepare(self, factories: Sequence[PayloadFactory]) -> PreparedRequestGroup:
        """Prepare the group from transformed payload builders."""
        return self.inner.prepare(
            tuple(partial(_transformed_payload, factory, self.transform) for factory in factories)
        )


def _transformed_payload(factory: PayloadFactory, transform: PayloadTransform) -> dict[str, Any]:
    """Build one payload and apply ``transform`` to it."""
    return transform(factory())


def _constant(request: PreparedRequest) -> RequestThunk:
    """Return a thunk yielding an already prepared request."""
    return lambda: request


def _deferred(factory: PayloadFactory) -> RequestThunk:
    """Return a thunk that renders and serializes its payload when called."""
    return lambda: PreparedRequest.from_payload(factory())


def client_protocol_for_prompting_strategy(strategy_name: str) -> str:
    """Return the client protocol implied by an evaluator prompting strategy.

    Both the evaluator (which dispatches requests) and the workflow (which
    records ``client_protocol`` in the run artifacts) derive the protocol from
    this one mapping, so the recorded value cannot drift from what ran.

    Args:
        strategy_name: Stable prompting strategy name (``current`` or ``jinja``).

    Returns:
        Client protocol identifier.
    """
    assert strategy_name in _CLIENT_PROTOCOL_BY_PROMPTING_STRATEGY, (
        f"no client protocol defined for prompting strategy {strategy_name!r}"
    )
    return _CLIENT_PROTOCOL_BY_PROMPTING_STRATEGY[strategy_name]


def request_dispatch_for_prompting_strategy(strategy_name: str) -> RequestGroupDispatchStrategy:
    """Return the dispatch strategy for an evaluator prompting strategy.

    Args:
        strategy_name: Stable prompting strategy name; legacy callers without a
            prompt config pass ``current``.

    Returns:
        Dispatch strategy whose protocol matches
        :func:`client_protocol_for_prompting_strategy`.
    """
    protocol = client_protocol_for_prompting_strategy(strategy_name)
    if protocol == PREBUILT_PAYLOAD_PROTOCOL:
        return PrebuiltPayloadDispatch()
    assert protocol == PER_REQUEST_RENDER_PROTOCOL, f"no dispatch strategy for {protocol!r}"
    return PerRequestPayloadDispatch()


async def send_request_group[ResponseT](
    group: PreparedRequestGroup,
    send: Callable[[PreparedRequest], Awaitable[ResponseT]],
) -> list[ResponseT | BaseException]:
    """Send every request of a prepared group concurrently.

    Each coroutine resolves its request (a no-op for prebuilt groups, the
    render for per-request groups) before its first ``await``, as the original
    per-request coroutines rendered before acquiring the semaphore. For
    per-request groups JSON serialization now also happens there, rather than
    inside ``session.post`` after the semaphore: the same work inside the
    energy window, slightly earlier.

    Args:
        group: Prepared request group.
        send: Evaluator-specific sender owning the HTTP call and its error policy.

    Returns:
        One response or exception per request, in dataset order.
    """

    async def one(request: RequestThunk) -> ResponseT:
        """Resolve and send one request."""
        return await send(request())

    return await asyncio.gather(*(one(request) for request in group.requests), return_exceptions=True)
