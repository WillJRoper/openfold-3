# SPDX-License-Identifier: Apache-2.0
"""MSA module ops (AF3 Algorithms 8-10), tiled across ranks.

The MSA ``m`` ([S, N, c_m], at most 1,024 rows) is replicated on every rank;
only the pair panels are split. Stock code: ``layers/outer_product_mean.py``,
``layers/msa.py`` (``MSAPairWeightedAveraging``), ``latent/msa_module.py``.

* Outer product mean: rows i of z need columns i of a and all of b, both
  computed from the replicated m, so each rank fills its own rows.
* Pair-weighted averaging: weights for query token q come from z row q
  (local), values from all of m; each rank updates MSA columns of its rows,
  and the columns are gathered.
"""

import torch

from openfold3.tiled.comm import Comm, gather_rows
from openfold3.tiled.ops.pairformer import pair_block
from openfold3.tiled.store import PairArray


def outer_product_mean(opm, m, msa_mask, z: PairArray, *, tile_rows: int, device):
    """Adds ``OuterProductMean(m)`` to ``z`` in place.

    Stock: ``a = linear_1(LN m) * mask``, ``b`` likewise;
    ``z[i, j] += linear_out(flatten(sum_s a[s, i] ⊗ b[s, j])) / (norm[i, j] + eps)``
    with ``norm = sum_s mask[s, i] * mask[s, j]``.

    Args:
        opm: Stock ``OuterProductMean``.
        m: ``[S, n_pad, c_m]`` MSA embedding (replicated).
        msa_mask: ``[S, n_pad]``.
        z: Pair panel, updated in place.
        tile_rows: Rows per tile (the intermediate is rows x N x c_hidden²).
        device: Compute device.
    """
    m, mk = m.to(device), msa_mask.to(device)
    ln = opm.layer_norm(m)
    a = opm.linear_1(ln) * mk[..., None]
    b = opm.linear_2(ln) * mk[..., None]
    rows = z.rows
    for i in range(rows.start, rows.stop, tile_rows):
        t = slice(i, min(i + tile_rows, rows.stop))
        outer = torch.einsum("sic,sje->ijce", a[:, t], b)
        outer = opm.linear_out(outer.reshape(*outer.shape[:2], -1))
        norm = torch.einsum("si,sj->ij", mk[:, t], mk)[..., None] + opm.eps
        zt = z.tile(t, slice(None))
        zt.copy_((zt.to(device) + outer / norm).to(zt.device))


def pair_weighted_averaging(
    comm: Comm, pwa, m, z: PairArray, mask: PairArray, *, tile_rows, device
):
    """``MSAPairWeightedAveraging`` update to m, on every rank.

    Args:
        comm: Communicator.
        pwa: Stock ``MSAPairWeightedAveraging``.
        m: ``[S, n_pad, c_m]`` MSA embedding (replicated).
        z: Pair panel.
        mask: Pair mask panel (stock passes the pair mask here).
        tile_rows: Query rows per tile.
        device: Compute device.

    Returns:
        The update ``[S, n_pad, c_m]`` (not yet added to m).
    """
    heads = pwa.no_heads
    mn = pwa.layer_norm_m(m.to(device))
    v = pwa.linear_v(mn)
    v = v.view(*v.shape[:-1], heads, -1)  # [S, K, H, C]
    rows, out = z.rows, []
    for i in range(rows.start, rows.stop, tile_rows):
        t = slice(i, min(i + tile_rows, rows.stop))
        zt = pwa.linear_z(pwa.layer_norm_z(z.tile(t, slice(None)).to(device)))
        bias = zt.permute(2, 0, 1) + pwa.inf * (
            mask.tile(t, slice(None)).to(device) - 1
        )
        w = torch.softmax(bias, dim=-1)  # [H, q, K]
        o = torch.einsum("hqk,skhc->sqhc", w, v)
        g = torch.sigmoid(pwa.linear_g(mn[:, t]))
        o = o * g.view(*g.shape[:-1], heads, -1)
        out.append(pwa.linear_o(o.reshape(*o.shape[:2], -1)))  # [S, q, c_m]
    cols = torch.cat(out, dim=1).transpose(0, 1).contiguous()  # [rows, S, c_m]
    return gather_rows(comm, z.part, cols).transpose(0, 1)


def _chunked(trans, m, mask, rows: int = 64):
    """``trans(m, mask)`` over MSA rows in chunks, as stock's
    ``transition_ckpt_chunk_size``: the SwiGLU hidden over the whole MSA is
    1,024 x N x 512 fp32 (26 GB at 12.5k tokens) on every rank."""
    return torch.cat(
        [
            trans(m[i : i + rows], mask=mask[i : i + rows])
            for i in range(0, m.shape[0], rows)
        ]
    )


def msa_module(comm: Comm, stack, m, msa_mask, z: PairArray, mask: PairArray, **kw):
    """Applies a stock ``MSAModuleStack``; updates ``z`` in place.

    Args:
        comm: Communicator.
        stack: Stock ``MSAModuleStack``.
        m: ``[S, n_pad, c_m]`` MSA embedding (replicated).
        msa_mask: ``[S, n_pad]``.
        z: Pair panel.
        mask: Pair mask panel.
        **kw: ``chunk``, ``tile_rows``, ``device``, ``flags`` as for ``pair_block``.
    """
    dev, rows = kw["device"], kw["tile_rows"]
    m, msa_mask = m.to(dev), msa_mask.to(dev)
    for blk in stack.blocks:
        if blk.opm_first:
            outer_product_mean(
                blk.outer_product_mean, m, msa_mask, z, tile_rows=rows, device=dev
            )
        if not blk.skip_msa_update:
            m = m + pair_weighted_averaging(
                comm, blk.msa_att_row, m, z, mask, tile_rows=rows, device=dev
            )
            m = m + _chunked(blk.msa_transition, m, msa_mask)
            if not blk.opm_first:
                outer_product_mean(
                    blk.outer_product_mean, m, msa_mask, z, tile_rows=rows, device=dev
                )
        pair_block(comm, blk.pair_stack, z, mask, **kw)
