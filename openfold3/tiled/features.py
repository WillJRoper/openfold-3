# SPDX-License-Identifier: Apache-2.0
"""Pair features built for one (rows, cols) tile from per-token inputs.

Stock code builds these as dense N x N tensors (``core/utils/relpos.py``,
``TemplatePairEmbedderAllAtom._embed_feats``): at 12.5k tokens the relpos
one-hot alone is about 87 GB. Here each is the same formula applied to row
and column slices of the per-token vectors, so only a tile is ever built.
Inputs are unbatched: ``[N]`` token vectors, ``[T, N, ...]`` template geometry.
"""

import torch
import torch.nn.functional as F

from openfold3.core.data.resources.residues import STANDARD_RESIDUES_WITH_GAP_3
from openfold3.core.utils.all_atom_multimer import make_transform_from_reference
from openfold3.core.utils.geometry.vector import Vec3Array
from openfold3.core.utils.tensor_utils import binned_one_hot


def ring_lengths(residue_index, asym_id, cyclic_mask) -> torch.Tensor:
    """Per-token ring length of its cyclic chain (0 for linear chains).

    Stock ``cyclic_offset`` uses ``max - min + 1`` of the residue indices of a
    chain's cyclic tokens; computed once per chain here, then sliced per tile.
    """
    out = torch.zeros_like(residue_index)
    if cyclic_mask is None or not cyclic_mask.any():
        return out
    for chain in torch.unique(asym_id[cyclic_mask]):
        sel = cyclic_mask & (asym_id == chain)
        r = residue_index[sel]
        out[sel] = r.max() - r.min() + 1
    return out


def _relpos(pi, pj, cond, clip, ring=None, same_ring=None):
    offset = pi[:, None] - pj[None, :]
    if ring is not None:
        # Wrap to the shorter way round, exactly as stock cyclic_offset.
        wrapped = (offset - ring * torch.round(offset / ring.clamp(min=1))).to(
            offset.dtype
        )
        offset = torch.where(same_ring, wrapped, offset)
    clipped = torch.clamp(offset + clip, min=0, max=2 * clip)
    final = torch.where(cond, clipped, torch.full_like(clipped, 2 * clip + 1))
    bins = torch.arange(0, 2 * clip + 2, device=final.device)
    return binned_one_hot(final, bins)


def relpos_tile(tok: dict, rows: slice, cols: slice, max_idx: int, max_chain: int):
    """``relpos_complex`` features for one tile.

    Args:
        tok: Unbatched token vectors: ``residue_index``, ``token_index``,
            ``asym_id``, ``entity_id``, ``sym_id``, and ``ring`` from
            ``ring_lengths`` (0 = not in a cyclic chain).
        rows: Global row slice.
        cols: Global column slice.
        max_idx: ``max_relative_idx``.
        max_chain: ``max_relative_chain``.

    Returns:
        ``[rows, cols, C]`` float32, the corresponding block of stock relpos.
    """

    def ij(k):
        return tok[k][rows], tok[k][cols]

    (ri, rj), (ai, aj), (ei, ej) = ij("residue_index"), ij("asym_id"), ij("entity_id")
    same_chain = ai[:, None] == aj[None, :]
    same_res = ri[:, None] == rj[None, :]
    same_entity = ei[:, None] == ej[None, :]
    ring_i, ring_j = ij("ring")
    same_ring = same_chain & (ring_i[:, None] > 0) & (ring_j[None, :] > 0)
    rel_pos = _relpos(ri, rj, same_chain, max_idx, ring_i[:, None], same_ring)
    ti, tj = ij("token_index")
    rel_token = _relpos(ti, tj, same_chain & same_res, max_idx)
    si, sj = ij("sym_id")
    rel_chain = _relpos(si, sj, same_entity, max_chain)
    return torch.cat(
        [rel_pos, rel_token, same_entity[..., None].to(rel_pos.dtype), rel_chain],
        dim=-1,
    )


def template_feats_tile(emb, tmpl: dict, asym_id, rows: slice, cols: slice):
    """``TemplatePairEmbedderAllAtom._embed_feats`` for one template slot and tile.

    Args:
        emb: Stock ``TemplatePairEmbedderAllAtom`` (its linears and bin config).
        tmpl: One slot, unbatched: ``template_pseudo_beta_coords [N, 3]``,
            ``template_pseudo_beta_mask [N]``, ``template_frame_atom_coords
            [N, 3, 3]``, ``template_backbone_frame_mask [N]``,
            ``template_restype [N]``.
        asym_id: ``[N]`` chain index.
        rows: Global row slice.
        cols: Global column slice.

    Returns:
        ``[rows, cols, c_t]``, the block of the stock embedding ``a``.
    """
    dtype = emb.dgram_linear.weight.dtype
    multichain = (asym_id[rows][:, None] == asym_id[cols][None, :])[..., None]
    pb = tmpl["template_pseudo_beta_mask"]
    pb_pair = (pb[rows][:, None] * pb[cols][None, :])[..., None] * multichain

    pos = tmpl["template_pseudo_beta_coords"].to(torch.float32)
    d = emb.distogram
    lower = torch.linspace(d.min_bin, d.max_bin, d.n_bins, device=pos.device) ** 2
    upper = torch.cat([lower[1:], lower.new_tensor([1e8])], dim=-1)
    dist2 = ((pos[rows][:, None, :] - pos[cols][None, :, :]) ** 2).sum(-1, keepdim=True)
    dgram = ((dist2 > lower) & (dist2 < upper)).float() * pb_pair

    bb = tmpl["template_backbone_frame_mask"]
    bb_2d = bb[rows][:, None] * bb[cols][None, :]
    bb_pair = bb_2d[..., None] * multichain
    frames = tmpl["template_frame_atom_coords"].to(torch.float32)

    def rigid(sl):
        f = frames[sl]
        return make_transform_from_reference(
            a_xyz=Vec3Array.from_array(f[..., 0, :]),
            b_xyz=Vec3Array.from_array(f[..., 1, :]),
            c_xyz=Vec3Array.from_array(f[..., 2, :]),
        )

    # Unit vector from token j to token i in token i's local frame.
    unit = (
        rigid(rows)[..., None]
        .inverse()
        .apply_to_point(rigid(cols).translation[None, :])
        .normalized()
    )
    x, y, z = ((c * bb_2d)[..., None] * multichain for c in (unit.x, unit.y, unit.z))

    onehot = F.one_hot(
        tmpl["template_restype"].long(), num_classes=len(STANDARD_RESIDUES_WITH_GAP_3)
    ).to(dtype)
    n_r, n_c = rows.stop - rows.start, cols.stop - cols.start
    ti = onehot[rows][:, None, :].expand(-1, n_c, -1)
    tj = onehot[cols][None, :, :].expand(n_r, -1, -1)

    a = emb.dgram_linear(dgram.to(dtype))
    a = a + emb.pseudo_beta_mask_linear(pb_pair.to(dtype))
    a = a + emb.aatype_linear_1(ti)
    a = a + emb.aatype_linear_2(tj)
    a = a + emb.x_linear(x.to(dtype))
    a = a + emb.y_linear(y.to(dtype))
    a = a + emb.z_linear(z.to(dtype))
    return a + emb.backbone_mask_linear(bb_pair.to(dtype))
