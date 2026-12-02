# SPDX-License-Identifier: Apache-2.0
"""Template embedder (AF3 Algorithm 16), one slot at a time, tiled across ranks.

Stock ``TemplateEmbedderAllAtom`` (``latent/template_module.py``) builds all
slots at once ([T, N, N, c_t]) and averages them, empty slots included:

    t_s = linear_z(LN z) + embed_feats(slot s)
    t_s = LN(pair_stack(t_s))                       (2 PairBlocks, tri-mul first)
    update = linear_t(relu(sum_s t_s / T))

Here slots are embedded, run through the tiled pair blocks and summed into an
accumulator one at a time, so only one slot's c_t panel is live.
"""

import torch

from openfold3.tiled.comm import Comm
from openfold3.tiled.features import template_feats_tile
from openfold3.tiled.ops.pairformer import pair_block
from openfold3.tiled.store import PairArray


def template_embedder(
    comm: Comm, te, tmpl: dict, asym_id, z: PairArray, mask: PairArray, **kw
):
    """Adds the template embedding to ``z``, in place.

    Args:
        comm: Communicator.
        te: Stock ``TemplateEmbedderAllAtom``.
        tmpl: Unbatched template features ``[T, N, ...]`` (keys ``template_*``).
        asym_id: ``[N]`` chain index.
        z: Pair panel.
        mask: Pair mask panel (stock uses the token pair mask for every slot).
        **kw: ``chunk``, ``tile_rows``, ``device``, ``flags`` as for ``pair_block``.
    """
    dev, tile_rows = kw["device"], kw["tile_rows"]
    pe, stack = te.template_pair_embedder, te.template_pair_stack
    assert all(b.tri_mul_first for b in stack.blocks), (
        "pair_block assumes tri-mul first"
    )
    n_templ = tmpl["template_restype"].shape[0]
    c_t = pe.linear_z.weight.shape[0]
    acc = PairArray.empty(z.part, z.rank, (c_t,), z.local.dtype, dev)
    acc.local.zero_()
    tiles = list(z.part.tiles(z.rank, tile_rows, z.part.n_pad))
    for s in range(n_templ):
        slot = {k: v[s].to(dev) for k, v in tmpl.items()}
        t = PairArray.empty(z.part, z.rank, (c_t,), z.local.dtype, dev)
        for rows, cols in tiles:
            zt = z.tile(rows, cols).to(dev)
            feats = template_feats_tile(pe, slot, asym_id.to(dev), rows, cols)
            t.tile(rows, cols).copy_(pe.linear_z(pe.layer_norm_z(zt)) + feats)
        for blk in stack.blocks:
            pair_block(comm, blk, t, mask, **kw)
        # LN per tile: a whole-panel LN would allocate one more c_t panel.
        for rows, cols in tiles:
            acc.tile(rows, cols).add_(stack.layer_norm(t.tile(rows, cols)))
        del t
    for rows, cols in tiles:
        upd = te.linear_t(torch.relu(acc.tile(rows, cols) / n_templ))
        zt = z.tile(rows, cols)
        zt.copy_((zt.to(dev) + upd).to(zt.device))
