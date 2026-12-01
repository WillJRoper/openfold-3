# SPDX-License-Identifier: Apache-2.0
"""The Pairformer (AF3 Algorithm 17), tiled across ranks.

Stock order, as ``PairBlock.forward`` and ``PairFormerBlock.forward`` run it
at inference (dropout off, ``_mask_trans=True``):

    z += tri_mul_out;  z += tri_mul_in
    z += tri_att_start;  z += tri_att_end (on zᵀ)
    z += pair_transition(z, mask=pair_mask)
    s += attn_pair_bias(s, z, single_mask)
    s += single_transition(s, mask=single_mask)

The single representation is token-sized and identical on every rank: the
pair-bias update is gathered, and the single transition is pointwise per
token, so every rank computes it alike.
"""

import torch

from openfold3.tiled.comm import Comm
from openfold3.tiled.ops.pointwise import map_tiles
from openfold3.tiled.ops.tri_att import pair_bias_attention, tri_att
from openfold3.tiled.ops.tri_mul import tri_mul
from openfold3.tiled.store import PairArray


def pair_block(
    comm: Comm,
    blk,
    z: PairArray,
    mask: PairArray,
    *,
    chunk: int,
    tile_rows: int,
    device,
    flags: dict | None = None,
) -> None:
    """Applies a stock ``PairBlock`` (pair stack of one Pairformer block) to ``z``.

    Args:
        comm: Communicator.
        blk: Stock ``PairBlock`` (non-fused projections).
        z: Pair panel, updated in place.
        mask: Pair mask panel.
        chunk: Channel chunk for triangle multiplication.
        tile_rows: Rows per tile for every op.
        device: Compute device.
        flags: Attention kernel flags (``tri_att.BACKENDS`` value).
    """
    kw = {"tile_rows": tile_rows, "device": device}
    tri_mul(comm, blk.tri_mul_out, z, mask, chunk=chunk, **kw)
    tri_mul(comm, blk.tri_mul_in, z, mask, chunk=chunk, **kw)
    tri_att(comm, blk.tri_att_start, z, mask, starting=True, flags=flags, **kw)
    tri_att(comm, blk.tri_att_end, z, mask, starting=False, flags=flags, **kw)
    trans = blk.pair_transition
    map_tiles(
        lambda x, m: x + trans(x, mask=m), z, z, (tile_rows, z.part.n_pad), device, mask
    )


def pairformer_block(
    comm: Comm,
    blk,
    s: torch.Tensor,
    z: PairArray,
    single_mask: torch.Tensor,
    mask: PairArray,
    **kw,
) -> torch.Tensor:
    """Applies a stock ``PairFormerBlock``; updates ``z`` in place, returns new s.

    Args:
        comm: Communicator.
        blk: Stock ``PairFormerBlock``.
        s: Single representation ``[n_pad, c_s]`` (same on every rank).
        z: Pair panel, updated in place.
        single_mask: ``[n_pad]`` token mask.
        mask: Pair mask panel.
        **kw: ``chunk``, ``tile_rows``, ``device``, ``flags`` as for ``pair_block``.

    Returns:
        The updated s, on ``kw["device"]``.
    """
    pair_block(comm, blk.pair_stack, z, mask, **kw)
    dev = kw["device"]
    s = s.to(dev) + pair_bias_attention(
        comm,
        blk.attn_pair_bias,
        s,
        z,
        single_mask,
        tile_rows=kw["tile_rows"],
        device=dev,
    )
    return s + blk.single_transition(s, mask=single_mask.to(dev))


def pairformer_stack(comm, stack, s, z, single_mask, mask, **kw) -> torch.Tensor:
    """Applies every block of a stock ``PairFormerStack``; see ``pairformer_block``."""
    for blk in stack.blocks:
        s = pairformer_block(comm, blk, s, z, single_mask, mask, **kw)
    return s
