# SPDX-License-Identifier: Apache-2.0
"""Stage checkpoints, resumable at any rank count.

A stage (e.g. ``trunk``, ``diffusion``) is saved as:

* ``{stage}.rank{r}.pt`` per rank: that rank's pair panels;
* ``{stage}.meta.pt`` from rank 0: replicated tensors, the old partition, and
  rank 0's CPU and CUDA RNG states (rank 0 makes every random draw);
* ``{stage}.done``, written last, so a stage killed mid-save is ignored.

Loading at a different rank count reads, for each new panel, the old panel
files that overlap its rows (memory-mapped, so only those rows are read).
"""

from pathlib import Path

import torch

from openfold3.tiled.comm import Comm
from openfold3.tiled.layout import Partition
from openfold3.tiled.store import PairArray


def done(directory: Path, stage: str) -> bool:
    """Whether ``stage`` was saved completely."""
    return (Path(directory) / f"{stage}.done").exists()


def save(
    comm: Comm,
    directory: Path,
    stage: str,
    part: Partition,
    panels: dict[str, PairArray],
    replicated: dict,
) -> None:
    """Saves a stage. Collective: every rank calls it.

    Args:
        comm: Communicator.
        directory: Checkpoint directory (shared by all ranks).
        stage: Stage name.
        part: Partition of the panels (recorded so loads can re-split).
        panels: Pair panels on ``part`` (may be empty).
        replicated: Tensors and values identical on every rank (saved once).
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{stage}.rank{comm.rank}.pt.tmp"
    torch.save({k: p.local.cpu() for k, p in panels.items()}, tmp)
    tmp.rename(d / f"{stage}.rank{comm.rank}.pt")
    if comm.rank == 0:
        meta = {
            "replicated": replicated,
            "n": part.n,
            "world": part.world,
            "align": part.align,
            "rng": torch.get_rng_state(),
            # Rank 0's own GPU only: a resume may see a different set of GPUs.
            "cuda_rng": torch.cuda.get_rng_state()
            if torch.cuda.is_available()
            else None,
        }
        torch.save(meta, d / f"{stage}.meta.pt")
    comm.barrier()
    if comm.rank == 0:
        (d / f"{stage}.done").touch()
    comm.barrier()


def load(comm: Comm, directory: Path, stage: str, device) -> tuple[dict, dict]:
    """Loads a stage onto the current rank count; restores rank 0's RNG.

    Args:
        comm: Communicator.
        directory: Checkpoint directory.
        stage: Stage name (must be ``done``).
        device: Where panels are placed.

    Returns:
        (panels, replicated): ``PairArray`` per name on the new partition, and
        the replicated values.
    """
    d = Path(directory)
    meta = torch.load(d / f"{stage}.meta.pt", weights_only=True)
    old = Partition(meta["n"], meta["world"], meta["align"])
    new = Partition(meta["n"], comm.size, meta["align"])
    mine = new.rows(comm.rank)
    out: dict[str, PairArray] = {}
    for r in range(old.world):
        src = old.rows(r)
        lo, hi = max(src.start, mine.start), min(src.stop, mine.stop)
        if lo >= hi:
            continue
        saved = torch.load(d / f"{stage}.rank{r}.pt", mmap=True, weights_only=True)
        for k, t in saved.items():
            if k not in out:
                out[k] = PairArray.empty(new, comm.rank, t.shape[2:], t.dtype, device)
            out[k].local[lo - mine.start : hi - mine.start] = t[
                lo - src.start : hi - src.start
            ]
    if comm.rank == 0:
        torch.set_rng_state(meta["rng"])
        if meta["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(meta["cuda_rng"])
    return out, meta["replicated"]
