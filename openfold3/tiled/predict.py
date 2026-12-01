# SPDX-License-Identifier: Apache-2.0
"""One query end to end, stage by stage, with optional stage checkpoints.

Stages: ``trunk`` (s_input, s, z), ``diffusion`` (positions), then
``confidence`` (rank 0's stock-format scores; not checkpointed). With a
checkpoint directory, finished stages are loaded rather than recomputed, at any
rank count, and rank 0's RNG resumes where it stopped. ``stop_after`` ends the
run after a stage, to split long runs across time-limited jobs.
"""

import logging
import time
from pathlib import Path

import torch

from openfold3.core.model.structure.pocket_constraints import _pocket_sampling_enabled
from openfold3.tiled import checkpoint
from openfold3.tiled.comm import Comm
from openfold3.tiled.confidence import confidence
from openfold3.tiled.diffusion import sample_diffusion
from openfold3.tiled.layout import Partition
from openfold3.tiled.model import run_trunk

logger = logging.getLogger(__name__)


def _report(comm: Comm, stage: str, t0: float, device) -> None:
    """Logs a stage's wall time and every rank's peak device memory during it."""
    cuda = torch.device(device).type == "cuda"
    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.0],
        device=device,
    )
    peaks = torch.cat(comm.all_gather(peak)).tolist()
    if cuda:  # so each stage reports its own peak
        torch.cuda.reset_peak_memory_stats(device)
    if comm.rank == 0:
        logger.info(
            "%s: %.0f s; peak GiB per rank %s",
            stage,
            time.perf_counter() - t0,
            " ".join(f"{p:.1f}" for p in peaks),
        )


@torch.no_grad()
def predict(
    comm: Comm,
    model,
    batch: dict,
    *,
    num_cycles: int,
    noise_schedule,
    n_samples: int,
    chunk: int,
    tile_rows: int,
    device,
    flags: dict | None = None,
    ckpt: Path | None = None,
    stop_after: str | None = None,
) -> dict | None:
    """Runs the trunk, diffusion and confidence heads.

    Args:
        comm: Communicator.
        model: Stock ``OpenFold3``, eval mode.
        batch: From ``tiled.model.share_batch``.
        num_cycles: Trunk cycles.
        noise_schedule: Stock ``create_noise_schedule`` output.
        n_samples: Diffusion samples.
        chunk: Triangle-multiplication channel chunk.
        tile_rows: Rows per tile.
        device: Compute device.
        flags: Attention kernel flags (trunk and confidence Pairformers).
        ckpt: Stage checkpoint directory, or None.
        stop_after: ``"trunk"`` or ``"diffusion"`` to stop once that stage is
            saved.

    Returns:
        ``s_input``, ``s``, ``z`` (this rank's panel), ``positions``
        ``[1, n_samples, N_atom, 3]``, and on rank 0 ``confidence_scores``
        (stock layout); None if stopped early.
    """
    if _pocket_sampling_enabled(batch):  # checked before hours of trunk
        raise NotImplementedError("pocket sampling is not supported by tiled runs")
    n = batch["token_mask"].shape[-1]
    part = Partition(n, comm.size)
    # What each stage's output depends on, so a stale checkpoint is refused.
    made_with = {"trunk": {"tokens": n, "cycles": num_cycles}}
    made_with["diffusion"] = {**made_with["trunk"], "samples": n_samples}
    t0 = time.perf_counter()
    if ckpt is not None and checkpoint.done(ckpt, "trunk"):
        panels, rep = checkpoint.load(comm, ckpt, "trunk", device)
        _same(ckpt, "trunk", rep, made_with)
        z, s_input, s = panels["z"], rep["s_input"].to(device), rep["s"].to(device)
    else:
        s_input, s, z = run_trunk(
            comm,
            model,
            batch,
            num_cycles,
            chunk=chunk,
            tile_rows=tile_rows,
            device=device,
            flags=flags,
        )
        if ckpt is not None:
            rep = {"s_input": s_input.cpu(), "s": s.cpu(), **made_with["trunk"]}
            checkpoint.save(comm, ckpt, "trunk", part, {"z": z}, rep)
    _report(comm, "trunk", t0, device)
    t0 = time.perf_counter()
    if stop_after == "trunk":
        return None
    # Trunk outputs are fp32, as stock's; a no-op unless the model is fp64 (tests).
    dtype = model.layer_norm_s.weight.dtype
    s_input, s, z.local = s_input.to(dtype), s.to(dtype), z.local.to(dtype)

    if ckpt is not None and checkpoint.done(ckpt, "diffusion"):
        rep = checkpoint.load(comm, ckpt, "diffusion", device)[1]
        _same(ckpt, "diffusion", rep, made_with)
        x = rep["positions"].to(device)
        if torch.device(device).type == "cuda":  # as sample_diffusion leaves it
            z.local = z.local.to("cpu").pin_memory()
    else:
        with torch.amp.autocast(
            device_type=torch.device(device).type, dtype=torch.float32
        ):
            x = sample_diffusion(
                comm,
                model,
                batch,
                s_input,
                s,
                z,
                noise_schedule,
                n_samples,
                tile_rows=tile_rows,
                device=device,
            )
        if ckpt is not None:
            rep = {"positions": x.cpu(), **made_with["diffusion"]}
            checkpoint.save(comm, ckpt, "diffusion", part, {}, rep)
    _report(comm, "diffusion", t0, device)
    t0 = time.perf_counter()
    if stop_after == "diffusion":
        return None
    res = confidence(
        comm,
        model,
        batch,
        s_input,
        s,
        z,
        x,
        chunk=chunk,
        tile_rows=tile_rows,
        device=device,
        flags=flags,
    )
    _report(comm, "confidence", t0, device)
    out = {"s_input": s_input, "s": s, "z": z, "positions": x}
    if res is not None:
        out["confidence_scores"] = res[0]
    return out


def _same(ckpt, stage: str, rep: dict, made_with: dict) -> None:
    """Raises if ``stage``'s checkpoint was made for another input or settings."""
    saved = {k: rep.get(k) for k in made_with[stage]}
    if saved != made_with[stage]:
        raise ValueError(
            f"{ckpt}: {stage} checkpoint was made with {saved}, this run has "
            f"{made_with[stage]}; delete it or rerun with the original settings"
        )
