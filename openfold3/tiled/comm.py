# SPDX-License-Identifier: Apache-2.0
"""Communication between ranks, and the two pair-tensor patterns built on it.

``Comm`` has four operations: a paired send/receive, all-gather, broadcast and
barrier. ``SingleComm`` serves one rank with no library; ``TorchComm`` wraps
``torch.distributed`` (NCCL on CUDA, gloo on CPU). An ``mpi4py`` backend can
sit behind the same interface if ever needed (plan §4.7).

``ring`` and ``transpose`` are the patterns the tiled ops use (plan §4.1).
Both are synchronous for now: a hop finishes before the caller computes on it.
# ponytail: no overlap of communication with compute yet; T1.5 measures
# whether it matters and adds a prefetching ring if so.
"""

import io
import os
from collections.abc import Iterator
from datetime import timedelta

import torch

from openfold3.tiled.layout import Partition


class Comm:
    """Interface every backend implements.

    Attributes:
        rank: This process's rank.
        size: Number of ranks.
    """

    rank: int
    size: int

    def exchange(
        self, send: torch.Tensor, dst: int, recv: torch.Tensor, src: int
    ) -> None:
        """Sends ``send`` to ``dst`` while receiving ``recv`` from ``src``.

        Args:
            send: Contiguous tensor to send.
            dst: Destination rank.
            recv: Contiguous buffer to fill.
            src: Source rank.
        """
        raise NotImplementedError

    def all_gather(self, t: torch.Tensor) -> list[torch.Tensor]:
        """Gathers one equal-shaped tensor from every rank, in rank order."""
        raise NotImplementedError

    def broadcast(self, t: torch.Tensor, src: int = 0) -> None:
        """Overwrites ``t`` on every rank with its value on ``src``."""
        raise NotImplementedError

    def barrier(self) -> None:
        """Blocks until every rank arrives."""
        raise NotImplementedError


class SingleComm(Comm):
    """The one-rank case. Exchanges are copies; collectives are no-ops."""

    rank, size = 0, 1

    def exchange(self, send, dst, recv, src):
        recv.copy_(send)

    def all_gather(self, t):
        return [t]

    def broadcast(self, t, src=0):
        pass

    def barrier(self):
        pass


class TorchComm(Comm):
    """``torch.distributed`` backend.

    Ranks come from the launcher: Slurm's ``srun`` (``SLURM_PROCID``,
    ``SLURM_NTASKS``) or ``torchrun`` (``RANK``, ``WORLD_SIZE``). The process
    group must already be initialised, or ``init`` creates one.

    NCCL moves only GPU tensors, so host-tier tensors are staged through a
    device buffer (the plan's bounce buffers, §4.7) and results copied back.
    # ponytail: the bounce buffer is allocated per call; preallocate it from
    # the planner's budget if allocation shows up in T1.5 profiles.
    """

    def __init__(self):
        if not torch.distributed.is_initialized():
            raise RuntimeError("call TorchComm.init() or init_process_group first")
        self.rank = torch.distributed.get_rank()
        self.size = torch.distributed.get_world_size()
        nccl = "nccl" in str(torch.distributed.get_backend())
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if nccl
            else torch.device("cpu")
        )

    def _staged(self, t: torch.Tensor) -> torch.Tensor:
        """``t`` itself if the backend can move it, else a copy on its device."""
        return t if t.device.type == self.device.type else t.to(self.device)

    @classmethod
    def init(cls, backend: str | None = None, timeout_min: float = 120) -> "TorchComm":
        """Initialises the default process group from the launcher's environment.

        Args:
            backend: ``nccl`` or ``gloo``; defaults to NCCL when CUDA is available.
            timeout_min: How long ranks wait for each other, here and in every
                collective. Long, because the other ranks wait in this call
                while rank 0 runs the stock front end (plan §4.5).

        Returns:
            The communicator.
        """
        env = os.environ
        rank = int(env.get("RANK", env.get("SLURM_PROCID", 0)))
        world = int(env.get("WORLD_SIZE", env.get("SLURM_NTASKS", 1)))
        backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
        kwargs = {}
        if backend == "nccl":
            local = int(env.get("LOCAL_RANK", env.get("SLURM_LOCALID", 0)))
            torch.cuda.set_device(local)
            kwargs["device_id"] = torch.device("cuda", local)
        torch.distributed.init_process_group(
            backend,
            rank=rank,
            world_size=world,
            timeout=timedelta(minutes=timeout_min),
            **kwargs,
        )
        return cls()

    def exchange(self, send, dst, recv, src):
        if dst == src == self.rank:
            recv.copy_(send)  # gloo crashes on a self-send (docs/tiled/measurements.md)
            return
        buf = self._staged(recv)
        ops = [
            torch.distributed.P2POp(torch.distributed.isend, self._staged(send), dst),
            torch.distributed.P2POp(torch.distributed.irecv, buf, src),
        ]
        for work in torch.distributed.batch_isend_irecv(ops):
            work.wait()
        if buf is not recv:
            recv.copy_(buf)

    def all_gather(self, t):
        x = self._staged(t.contiguous())
        out = [torch.empty_like(x) for _ in range(self.size)]
        torch.distributed.all_gather(out, x)
        return out if x is t else [o.to(t.device) for o in out]

    def broadcast(self, t, src=0):
        x = self._staged(t)
        torch.distributed.broadcast(x, src)
        if x is not t:
            t.copy_(x)

    def barrier(self):
        torch.distributed.barrier()


def ring(
    comm: Comm, part: Partition, panel: torch.Tensor
) -> Iterator[tuple[int, torch.Tensor]]:
    """Passes every rank's panel around the ring, so each rank sees all of them.

    Each rank sends to ``rank + 1`` and receives from ``rank - 1``; after
    ``size - 1`` hops every panel has visited every rank. Panels may differ in
    length by a row, so buffers are sized to the largest.

    Args:
        comm: Communicator.
        part: Partition that ``panel`` follows (dimension 0 = this rank's rows).
        panel: This rank's panel, ``[rows, ...]``.

    Yields:
        (owner, block): A rank and its panel. Use ``block`` before the next
        iteration: its buffer is reused for a later hop.
    """
    rank, size = comm.rank, comm.size
    yield rank, panel
    rest = panel.shape[1:]
    longest = max(part.panel_rows(r) for r in range(size))
    bufs = [panel.new_empty(longest, *rest) for _ in range(min(size - 1, 2))]
    cur = panel
    for hop in range(1, size):
        owner = (rank - hop) % size
        # Send what we hold now (padded to the common length), receive the next.
        out = (
            cur
            if cur.shape[0] == longest
            else torch.cat([cur, cur.new_zeros(longest - cur.shape[0], *rest)])
        )
        buf = bufs[hop % len(bufs)]
        comm.exchange(out.contiguous(), (rank + 1) % size, buf, (rank - 1) % size)
        cur = buf[: part.panel_rows(owner)]
        yield owner, cur


def transpose(comm: Comm, part: Partition, panel: torch.Tensor) -> torch.Tensor:
    """Returns this rank's row panel of the transposed pair tensor.

    Rank r owns rows R_r of z; afterwards it owns rows R_r of zᵀ, that is
    columns R_r of z. In round k it sends ``z[R_r, R_{r+k}]ᵀ`` to rank r + k
    and receives ``z[R_{r-k}, R_r]ᵀ`` from rank r - k, which is block
    ``zᵀ[R_r, R_{r-k}]``. Rounds are pairwise, so no rank waits on two.

    Args:
        comm: Communicator.
        part: Partition of both z and zᵀ.
        panel: ``z[R_r, :, ...]``, shape ``[rows, n_pad, ...]``.

    Returns:
        ``zᵀ[R_r, :, ...]``, same shape and dtype.
    """
    rank, size = comm.rank, comm.size
    out = torch.empty_like(panel)
    for k in range(size):
        dst, src = (rank + k) % size, (rank - k) % size
        send = panel[:, part.rows(dst)].transpose(0, 1).contiguous()
        recv = out[:, part.rows(src)]
        if recv.is_contiguous():
            comm.exchange(send, dst, recv, src)
        else:  # a column block of a row panel is strided; receive into a buffer
            buf = panel.new_empty(recv.shape)
            comm.exchange(send, dst, buf, src)
            recv.copy_(buf)
    return out


def gather_rows(comm: Comm, part: Partition, panel: torch.Tensor) -> torch.Tensor:
    """Concatenates every rank's ``[rows, ...]`` panel, in rank order.

    Panels may differ by a row, so each is padded to the longest for the
    all-gather and trimmed after.

    Args:
        comm: Communicator.
        part: Partition that ``panel`` follows along dimension 0.
        panel: This rank's rows.

    Returns:
        ``[n_pad, ...]`` on every rank.
    """
    longest = max(part.panel_rows(r) for r in range(comm.size))
    pad = longest - panel.shape[0]
    if pad:
        panel = torch.cat([panel, panel.new_zeros(pad, *panel.shape[1:])])
    blocks = comm.all_gather(panel)
    return torch.cat([b[: part.panel_rows(r)] for r, b in enumerate(blocks)])


def broadcast_from_root(comm: Comm, t: torch.Tensor | None, like: torch.Tensor):
    """Broadcasts a tensor whose shape only rank 0 knows (e.g. a sampled MSA).

    Args:
        comm: Communicator.
        t: The tensor on rank 0; ignored elsewhere.
        like: Any tensor with the target dtype and device.

    Returns:
        ``t`` on every rank.
    """
    shape = torch.zeros(8, dtype=torch.int64, device=like.device)
    if comm.rank == 0:
        shape[0] = t.dim()
        shape[1 : 1 + t.dim()] = torch.tensor(t.shape)
    comm.broadcast(shape)
    dims = shape[1 : 1 + int(shape[0])].tolist()
    out = t.to(like).contiguous() if comm.rank == 0 else like.new_empty(dims)
    comm.broadcast(out)
    return out


def broadcast_object(comm: Comm, obj):
    """Sends rank 0's ``obj`` (tensors, dicts, lists, strings, numbers) to every rank.

    Serialised with ``torch.save`` and read back with ``weights_only=True``, so
    only plain data crosses, never code.

    Args:
        comm: Communicator.
        obj: The object on rank 0; ignored elsewhere.

    Returns:
        ``obj`` on every rank (CPU tensors on ranks other than 0).
    """
    if comm.size == 1:
        return obj
    t = None
    if comm.rank == 0:
        buf = io.BytesIO()
        torch.save(obj, buf)
        t = torch.frombuffer(bytearray(buf.getvalue()), dtype=torch.uint8)
    t = broadcast_from_root(comm, t, torch.empty(0, dtype=torch.uint8))
    if comm.rank == 0:
        return obj
    return torch.load(io.BytesIO(t.numpy().tobytes()), weights_only=True)
