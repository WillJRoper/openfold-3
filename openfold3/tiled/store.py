# SPDX-License-Identifier: Apache-2.0
"""Storage for one rank's share of a pair tensor, and tile streaming.

A ``PairArray`` is one rank's row panel ``[rows, n_pad, *channels]`` of a
global ``[n_pad, n_pad, *channels]`` tensor. The panel lives in one tier: the
compute device, or (pinned) host memory when the device has no room.
``stream_tiles`` moves tiles to the device, prefetching on CUDA/ROCm and
copying synchronously elsewhere.
"""

from collections.abc import Iterable, Iterator
from contextlib import nullcontext

import torch

from openfold3.tiled.comm import Comm, gather_rows
from openfold3.tiled.layout import Partition


class PairArray:
    """One rank's row panel of a distributed pair tensor.

    Attributes:
        part: Row partition.
        rank: Owning rank.
        local: The panel, ``[rows, n_pad, *channels]``.
    """

    def __init__(self, part: Partition, rank: int, local: torch.Tensor):
        rows = part.panel_rows(rank)
        if local.shape[:2] != (rows, part.n_pad):
            raise ValueError(
                f"panel {tuple(local.shape[:2])} != ({rows}, {part.n_pad})"
            )
        self.part, self.rank, self.local = part, rank, local

    @classmethod
    def empty(
        cls, part, rank, channels=(), dtype=torch.float32, device="cpu", pin=False
    ):
        """Allocates an uninitialised panel.

        Args:
            part: Row partition.
            rank: Owning rank.
            channels: Trailing dimensions, e.g. ``(128,)``.
            dtype: Element type.
            device: Tier: the compute device, or ``"cpu"`` for host memory.
            pin: Pin host memory so copies to the GPU can be asynchronous.
                # ponytail: plain pinned allocation (PyTorch rounds it up to a
                # power of two); switch to fixed slabs if profiles show the waste.

        Returns:
            The array.
        """
        shape = (part.panel_rows(rank), part.n_pad, *channels)
        pin = pin and torch.device(device).type == "cpu" and torch.cuda.is_available()
        return cls(
            part, rank, torch.empty(shape, dtype=dtype, device=device, pin_memory=pin)
        )

    @classmethod
    def from_full(cls, full: torch.Tensor, part: Partition, rank: int):
        """This rank's rows of a full ``[n_pad, n_pad, ...]`` tensor (for tests)."""
        return cls(part, rank, full[part.rows(rank)].clone())

    @property
    def rows(self) -> slice:
        """Global rows of this panel."""
        return self.part.rows(self.rank)

    def tile(self, rows: slice, cols: slice) -> torch.Tensor:
        """A view of the tile at global ``rows`` (within this panel) and ``cols``."""
        start = self.rows.start
        return self.local[rows.start - start : rows.stop - start, cols]

    def gather_full(self, comm: Comm) -> torch.Tensor:
        """The whole tensor on every rank. N² memory: tests and small inputs only."""
        return gather_rows(comm, self.part, self.local)


def stream_tiles(
    array: PairArray, tiles: Iterable[tuple[slice, slice]], device: torch.device
) -> Iterator[tuple[slice, slice, torch.Tensor]]:
    """Yields each tile of ``array`` on ``device``, prefetching the next one.

    Tiles already on ``device`` are yielded as views (no copy). Host tiles are
    copied; on CUDA the copy of tile i + 1 runs on a side stream while tile i
    is used.

    Args:
        array: Source panel.
        tiles: (rows, cols) global slices, e.g. from ``Partition.tiles``.
        device: Compute device.

    Yields:
        (rows, cols, tile): The slices and the tile on ``device``.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:  # tensors report cuda:N
        device = torch.device("cuda", torch.cuda.current_device())
    if array.local.device == device:
        for rows, cols in tiles:
            yield rows, cols, array.tile(rows, cols)
        return
    cuda = device.type == "cuda"
    copy = torch.cuda.Stream(device) if cuda else None

    def fetch(rows, cols):
        done = None
        with torch.cuda.stream(copy) if cuda else nullcontext():
            t = array.tile(rows, cols).to(device, non_blocking=cuda)
            if cuda:
                done = torch.cuda.Event()
                done.record(copy)
        return rows, cols, t, done

    it = iter(tiles)
    nxt = next(it, None)
    pending = fetch(*nxt) if nxt else None
    while pending:
        rows, cols, t, done = pending
        nxt = next(it, None)
        pending = fetch(*nxt) if nxt else None  # start the next copy first
        if done is not None:
            torch.cuda.current_stream(device).wait_event(done)
            t.record_stream(torch.cuda.current_stream(device))
        yield rows, cols, t
