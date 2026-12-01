# SPDX-License-Identifier: Apache-2.0
"""Triangle attention (AF3 Algorithms 14 and 15) and the Pairformer's
attention with pair bias (Algorithm 24), tiled across ranks.

Triangle attention, starting node (``layers/triangular_attention.py``):

    x = LN(z);  bias[h, q, k] = linear_z(x)[q, k, h]
    z[i] += mha(x[i], x[i], biases=[inf * (mask[i] - 1), bias])

Each row i attends within itself, so rows are local; only the bias, which
every row shares, is gathered (N² x heads; 2.5 GB fp32 at 12.5k). Rows go
through OF3's own ``Attention`` in stock shapes, so its fused kernels apply.

Ending node: ``PairBlock`` runs the same module on zᵀ with
``transpose_bias=True`` (``latent/base_blocks.py``). Its bias is therefore
``linear_z(LN(z))`` in z's own orientation, built from the untransposed
panels; queries, keys and values come from zᵀ, so z is transposed there and
back.

Pair-bias attention updates the single representation s: each rank computes
the queries of its own rows (its bias rows are local) against every key, and
the rows are gathered.
"""

import time

import torch

from openfold3.tiled.comm import Comm, gather_rows, transpose
from openfold3.tiled.store import PairArray

# Kernel choices OF3's Attention accepts, in the order tried (plan §4.3).
BACKENDS = {
    "cueq": {"use_cueq_triangle_kernels": True},
    "triton": {"use_triton_triangle_kernels": True},
    "deepspeed": {"use_deepspeed_evo_attention": True},
    "lma": {"use_lma": True},
    "plain": {},
}


def _bias(comm, mod, z: PairArray, tile_rows, device) -> torch.Tensor:
    """``[1, 1, H, n_pad, n_pad]`` triangle bias from every rank's rows."""
    rows = z.part.panel_rows(z.rank)
    parts = [
        mod.linear_z(mod.layer_norm(z.local[i : i + tile_rows].to(device)))
        for i in range(0, rows, tile_rows)
    ]
    full = gather_rows(comm, z.part, torch.cat(parts))  # [n, n, H]
    return full.permute(2, 0, 1)[None, None]


# Score budget per call for the plain kernel, which materialises
# [rows, H, n, n] scores (fused kernels do not): 64 rows at 12.5k tokens would
# be 159 GB.
PLAIN_SCORE_BYTES = 2 * 2**30


def _attend_rows(mod, src, mask, bias, tile_rows, device, flags):
    """Adds row attention to ``src`` (``[rows, n, C]``, this rank's rows), in place."""
    step = tile_rows
    if not flags:
        row_bytes = bias.shape[2] * src.shape[1] ** 2 * src.element_size()
        step = max(1, min(tile_rows, PLAIN_SCORE_BYTES // row_bytes))
    for i in range(0, src.shape[0], step):
        t = slice(i, min(i + step, src.shape[0]))
        x = mod.layer_norm(src[t].to(device))[None]  # stock shapes: batch dim 1
        mask_bias = (mod.inf * (mask[t].to(device) - 1))[None, :, None, None, :]
        out = mod.mha(q_x=x, kv_x=x, biases=[mask_bias, bias], **flags)[0]
        src[t] = (src[t].to(device) + out).to(src.device)


def tri_att(
    comm: Comm,
    mod,
    z: PairArray,
    mask: PairArray,
    *,
    starting: bool,
    tile_rows: int,
    device: torch.device | str,
    flags: dict | None = None,
) -> None:
    """Adds starting- or ending-node triangle attention to ``z``, in place.

    Args:
        comm: Communicator; ``z`` and ``mask`` are this rank's panels.
        mod: Stock ``TriangleAttention`` (``PairBlock.tri_att_start`` or
            ``tri_att_end``; both are built as starting-node modules).
        z: Pair panel ``[rows, n_pad, c_z]``; updated in place.
        mask: Pair mask panel ``[rows, n_pad]``.
        starting: Starting node (rows of z) or ending node (rows of zᵀ).
        tile_rows: Rows per attention call.
        device: Compute device.
        flags: Kernel flags for OF3's ``Attention`` (a ``BACKENDS`` value).
    """
    flags = flags or {}
    bias = _bias(comm, mod, z, tile_rows, device)  # from z before the update
    if starting:
        _attend_rows(mod, z.local, mask.local, bias, tile_rows, device, flags)
        return
    zt = transpose(comm, z.part, z.local)
    mt = transpose(comm, z.part, mask.local)
    _attend_rows(mod, zt, mt, bias, tile_rows, device, flags)
    z.local.copy_(transpose(comm, z.part, zt))


def pair_bias_attention(
    comm: Comm,
    mod,
    s: torch.Tensor,
    z: PairArray,
    single_mask: torch.Tensor,
    *,
    tile_rows: int,
    device: torch.device | str,
) -> torch.Tensor:
    """The Pairformer's attention-with-pair-bias update to s.

    Mirrors ``AttentionPairBias.forward`` as ``PairFormerBlock`` calls it
    (plain path, high-precision attention), one block of query rows at a time.

    Args:
        comm: Communicator.
        mod: Stock ``AttentionPairBias``.
        s: Single representation ``[n_pad, c_s]``, identical on every rank.
        z: Pair panel ``[rows, n_pad, c_z]``.
        single_mask: ``[n_pad]`` token mask.
        tile_rows: Query rows per call.
        device: Compute device.

    Returns:
        The update ``[n_pad, c_s]`` (not yet added to s), on every rank.
    """
    a = mod.layer_norm_a(s.to(device))[None]  # [1, n, c_s]
    mask_bias = (mod.inf * (single_mask.to(device) - 1))[None, None, None, :]
    rows = z.rows
    out = []
    for i in range(rows.start, rows.stop, tile_rows):
        t = slice(i, min(i + tile_rows, rows.stop))
        zt = z.tile(t, slice(None)).to(device)
        bias = mod.linear_z(mod.layer_norm_z(zt)).permute(2, 0, 1)[None]  # [1,H,t,n]
        out.append(
            mod.mha(
                q_x=a[:, t],
                kv_x=a,
                biases=[mask_bias, bias],
                use_high_precision=True,
            )[0]
        )
    return gather_rows(comm, z.part, torch.cat(out))


def choose_backend(mod, z_rows: torch.Tensor, device, candidates=BACKENDS, reps=2):
    """Picks the fastest attention backend that matches the plain path.

    Runs each candidate on one row block (stock shapes, random bias), rejects
    any that error or disagree with ``plain`` beyond fp32 rounding, and
    returns the fastest.

    Args:
        mod: Stock ``TriangleAttention``.
        z_rows: A representative ``[rows, n, c_z]`` block (rows small).
        device: Compute device.
        candidates: Name -> flags.
        reps: Timed repetitions per candidate.

    Returns:
        (name, flags, timings): The choice and seconds per call for each
        candidate that passed.
    """
    x = mod.layer_norm(z_rows.to(device))[None]
    n, heads = x.shape[-2], mod.linear_z.weight.shape[0]
    g = torch.Generator(device=device).manual_seed(0)
    bias = torch.randn(1, 1, heads, n, n, device=device, generator=g, dtype=x.dtype)
    mask_bias = torch.zeros(1, x.shape[1], 1, 1, n, device=device, dtype=x.dtype)

    cuda = torch.device(device).type == "cuda"

    def run(flags):
        return mod.mha(q_x=x, kv_x=x, biases=[mask_bias, bias], **flags)

    with torch.no_grad():
        ref = run({})
        timings = {}
        for name, flags in candidates.items():
            try:
                out = run(flags)
                if not torch.allclose(out, ref, rtol=1e-3, atol=1e-3):
                    continue
                if cuda:
                    torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(reps):
                    run(flags)
                if cuda:
                    torch.cuda.synchronize()
                timings[name] = (time.perf_counter() - t) / reps
            except Exception:  # unavailable kernel, unsupported shape
                continue
    name = min(timings, key=timings.get)
    return name, candidates[name], timings
