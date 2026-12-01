# SPDX-License-Identifier: Apache-2.0
"""Triangle multiplicative update (AF3 Algorithms 12 and 13), tiled across ranks.

Stock maths (``layers/triangular_multiplicative_update.py``), with
``LN = layer_norm_in``:

    a = mask * sigmoid(linear_a_g(LN z)) * linear_a_p(LN z)      (b likewise)
    outgoing: x[i, j, c] = sum_k a[i, k, c] * b[j, k, c]
    incoming: x[i, j, c] = sum_k a[k, i, c] * b[k, j, c]
    z += sigmoid(linear_g(LN z)) * linear_z(layer_norm_out(x))

Tiled (plan §4.3): channels are independent until ``layer_norm_out``, so the
contraction runs one channel chunk at a time. Each chunk of a and b is
projected on the fly from this rank's rows; the b chunk travels the ring, and
each received block fills columns of x. Incoming is outgoing applied to zᵀ:
one transpose of z (and the mask) gives every rank the rows it needs. The
output gate always uses the untransposed z.
"""

import torch
import torch.nn.functional as F

from openfold3.core.model.layers.triangular_multiplicative_update import (
    TriangleMultiplicativeUpdate,
)
from openfold3.tiled.comm import Comm, ring, transpose
from openfold3.tiled.store import PairArray


def _gated(mod, which: str, ln: torch.Tensor, m: torch.Tensor, cs: slice):
    """Channels ``cs`` of ``a`` or ``b``: mask * sigmoid(g(LN z)) * p(LN z).

    Uses the module's own weights, sliced, so only the chunk is computed.
    """
    p, g = getattr(mod, f"linear_{which}_p"), getattr(mod, f"linear_{which}_g")

    def lin(layer):
        bias = None if layer.bias is None else layer.bias[cs]
        return F.linear(ln, layer.weight[cs], bias)

    return m[..., None] * torch.sigmoid(lin(g)) * lin(p)


def tri_mul(
    comm: Comm,
    mod: TriangleMultiplicativeUpdate,
    z: PairArray,
    mask: PairArray,
    *,
    chunk: int,
    tile_rows: int,
    device: torch.device | str,
) -> None:
    """Adds the triangle multiplicative update to ``z``, in place.

    Args:
        comm: Communicator; ``z`` and ``mask`` are this rank's panels.
        mod: Stock ``TriangleMultiplicationOutgoing`` or ``...Incoming``; its
            ``_outgoing`` flag picks the variant.
        z: Pair panel ``[rows, n_pad, c_z]``; updated in place.
        mask: Pair mask panel ``[rows, n_pad]`` (zero on padding).
        chunk: Channels of a and b per contraction pass.
        tile_rows: Rows per projection and output tile.
        device: Compute device.
    """
    part, rows = z.part, z.part.panel_rows(z.rank)
    # Incoming: rows of zᵀ are the columns of z that this rank's outputs sum over.
    src = z.local if mod._outgoing else transpose(comm, part, z.local)
    src_mask = mask.local if mod._outgoing else transpose(comm, part, mask.local)
    hidden = mod.linear_a_p.weight.shape[0]
    x = torch.empty(hidden, rows, part.n_pad, dtype=z.local.dtype, device=device)

    for c0 in range(0, hidden, chunk):
        cs = slice(c0, min(c0 + chunk, hidden))
        a = torch.empty(rows, cs.stop - c0, part.n_pad, dtype=x.dtype, device=device)
        b = torch.empty_like(a)  # [rows, c', n]: rows first, as the ring sends
        for i in range(0, rows, tile_rows):
            t = slice(i, min(i + tile_rows, rows))
            ln = mod.layer_norm_in(src[t].to(device))
            m = src_mask[t].to(device)
            a[t] = _gated(mod, "a", ln, m, cs).transpose(1, 2)
            b[t] = _gated(mod, "b", ln, m, cs).transpose(1, 2)
        a = a.transpose(0, 1)  # [c', rows, k]
        for owner, block in ring(comm, part, b):
            cols = part.rows(owner)
            x[cs, :, cols] = torch.bmm(a, block.transpose(0, 1).transpose(1, 2))
        del a, b

    for i in range(0, rows, tile_rows):
        t = slice(i, min(i + tile_rows, rows))
        zt = z.local[t].to(device)
        gate = torch.sigmoid(mod.linear_g(mod.layer_norm_in(zt)))
        upd = gate * mod.linear_z(mod.layer_norm_out(x[:, t].permute(1, 2, 0)))
        z.local[t] = (zt + upd).to(z.local.device)
