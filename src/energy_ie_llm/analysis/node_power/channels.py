"""Which BMC telemetry per-GPU channel (``hpc.cluster.<node>.gpuN.power``) belongs to a GPU of ours."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass


class GpuChannelMapping(ABC):
    """Maps a GPU's PCI bus id to the index ``N`` of its BMC power channel ``gpuN.power``."""

    @abstractmethod
    def channel(self, pci_bus_id: str) -> int:
        """Return the BMC channel index of the GPU at ``pci_bus_id`` (e.g. ``00000000:A6:00.0``)."""


@dataclass(frozen=True)
class PciOrderMapping(GpuChannelMapping):
    """Channel index = position of the GPU's PCI bus number in the node's fixed bus order.

    On this cluster the BMC numbers a node's four H100 in PCI order (bus 06, 26, A6, C6 -> gpu0..gpu3); checked on
    2026-11-25 by the best-correlating channel of every single-GPU B2 NER run .

    Attributes:
        bus_order: PCI bus numbers (two hex digits, upper case) in BMC channel order.
    """

    bus_order: Sequence[str]

    def __post_init__(self) -> None:
        """Fail early on an empty or duplicated order."""
        assert self.bus_order, "bus_order must not be empty"
        assert len(set(self.bus_order)) == len(self.bus_order), f"duplicate bus numbers in {self.bus_order}"

    def channel(self, pci_bus_id: str) -> int:
        """Return the index of the bus number (third-from-last colon field) in ``bus_order``."""
        parts = pci_bus_id.split(":")
        assert len(parts) == 3, f"unexpected PCI bus id {pci_bus_id!r}"
        bus = parts[1].upper()
        assert bus in self.bus_order, f"PCI bus {bus} of {pci_bus_id} not in {list(self.bus_order)}"
        return list(self.bus_order).index(bus)
