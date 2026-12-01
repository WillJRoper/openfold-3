# SPDX-License-Identifier: Apache-2.0
"""The trunk (AF3 Algorithm 1 lines 1-14), tiled across ranks.

Mirrors stock ``OpenFold3.run_trunk`` (``projects/of3_all_atom/model.py``) step
for step, at inference:

    s_input, s_init, z_init = input_embedder(batch)
    for each cycle:
        z = z_init + linear_z(LN z)
        z += template_embedder(z)
        m = msa_module_embedder(batch, s_input)       (random MSA subsample)
        z = msa_module(m, z)
        s = s_init + linear_s(LN s)
        s, z = pairformer_stack(s, z)

Token-sized tensors (s, s_input, m) are replicated; pair tensors are row
panels. Anything that is computed once and draws random numbers or could
differ between ranks (atom encoder, MSA subsample) runs on rank 0 and is
broadcast, so rank 0 consumes the RNG exactly as stock does.
"""

import logging
import time

import torch

from openfold3.tiled.comm import Comm, broadcast_from_root, broadcast_object
from openfold3.tiled.features import relpos_tile, ring_lengths
from openfold3.tiled.layout import Partition
from openfold3.tiled.ops.msa import msa_module
from openfold3.tiled.ops.pairformer import pairformer_stack
from openfold3.tiled.ops.template import template_embedder
from openfold3.tiled.store import PairArray

logger = logging.getLogger(__name__)
TOKEN_KEYS = ("residue_index", "token_index", "asym_id", "entity_id", "sym_id")
# Read only by rank 0 (MSA subsampling); the raw MSA never leaves it (plan §4.5).
MSA_KEYS = ("msa", "has_deletion", "deletion_value", "msa_mask", "num_paired_seqs")


def share_batch(comm: Comm, batch: dict | None) -> dict:
    """Gives every rank the features ``run_trunk`` reads; rank 0 keeps its own.

    Args:
        comm: Communicator.
        batch: Rank 0's stock feature dict (batch size 1); ignored elsewhere.

    Returns:
        Rank 0: ``batch`` itself. Others: its top-level tensors except the
        MSA, on the CPU.
    """
    # ponytail: token_bonds goes whole (N² bytes as uint8, 156 MB at 12.5k);
    # send each rank only its rows if that ever matters.
    sent = None
    if comm.rank == 0:
        sent = {
            k: v.cpu()
            for k, v in batch.items()
            if isinstance(v, torch.Tensor) and k not in MSA_KEYS
        }
        sent["token_bonds"] = sent["token_bonds"].to(torch.uint8)
    got = broadcast_object(comm, sent)
    return batch if comm.rank == 0 else got


def _pad(t: torch.Tensor, n_pad: int, dim: int = 0) -> torch.Tensor:
    """Zero-pads dimension ``dim`` of ``t`` to ``n_pad``."""
    extra = n_pad - t.shape[dim]
    if not extra:
        return t
    shape = list(t.shape)
    shape[dim] = extra
    return torch.cat([t, t.new_zeros(shape)], dim=dim)


def _crop(full: torch.Tensor, rows: slice, cols: slice, n: int) -> torch.Tensor:
    """Tile of an unpadded ``[n, n]`` tensor at padded slices; zeros outside."""
    out = full.new_zeros(rows.stop - rows.start, cols.stop - cols.start)
    r, c = min(rows.stop, n), min(cols.stop, n)
    if r > rows.start and c > cols.start:
        out[: r - rows.start, : c - cols.start] = full[rows.start : r, cols.start : c]
    return out


def token_vectors(batch: dict, n_pad: int, device) -> dict:
    """Padded ``[n_pad]`` token vectors that ``features.relpos_tile`` reads."""
    tok = {k: _pad(batch[k][0].to(device), n_pad) for k in TOKEN_KEYS}
    cyc = batch.get("cyclic_mask")
    tok["ring"] = ring_lengths(
        tok["residue_index"],
        tok["asym_id"],
        None if cyc is None else _pad(cyc[0].to(device), n_pad),
    )
    return tok


def input_embedder(
    comm: Comm, emb, batch: dict, part: Partition, rank: int, *, tile_rows, device
):
    """Tiled ``InputEmbedderAllAtom``.

    Args:
        comm: Communicator.
        emb: Stock ``InputEmbedderAllAtom``.
        batch: Stock feature dict with batch size 1 (atom features needed on
            rank 0 only).
        part: Token partition.
        rank: This rank.
        tile_rows: Rows per tile (relpos is rows x N x 139 channels).
        device: Compute device.

    Returns:
        (s_input, s_init, z_init): ``[n_pad, c_s_input]`` and ``[n_pad, c_s]``,
        replicated, and ``z_init(rows, cols)``, which builds one tile of the
        pair embedding. It is rebuilt each cycle rather than held, which saves
        a c_z panel (80 GB / P at 12.5k tokens; plan §4.3).
    """
    n, n_pad = batch["token_mask"].shape[-1], part.n_pad
    dtype = emb.linear_s.weight.dtype
    a = None
    if comm.rank == 0:
        with torch.amp.autocast(
            device_type=torch.device(device).type, dtype=torch.float32
        ):
            a, _, _, _ = emb.atom_attn_enc(
                batch=batch, use_high_precision_attention=True
            )
        a = a[0].to(dtype)
    a = broadcast_from_root(comm, a, torch.empty(0, dtype=dtype, device=device))
    feats = [
        batch["restype"][0],
        batch["profile"][0],
        batch["deletion_mean"][0, :, None],
    ]
    s_input = torch.cat([a, *(f.to(device, dtype) for f in feats)], dim=-1)
    s_input = _pad(s_input, n_pad)
    s_init = emb.linear_s(s_input)
    zi, zj = emb.linear_z_i(s_input), emb.linear_z_j(s_input)

    tok = token_vectors(batch, n_pad, device)
    bonds = batch["token_bonds"][0]

    def z_init(rows, cols):
        z = zi[rows, None] + zj[None, cols]
        rel = relpos_tile(tok, rows, cols, emb.max_relative_idx, emb.max_relative_chain)
        z = z + emb.linear_relpos(rel.to(dtype))
        tb = _crop(bonds, rows, cols, n).to(device, dtype)
        return z + emb.linear_token_bonds(tb[..., None])

    return s_input, s_init, z_init


def run_trunk(
    comm: Comm,
    model,
    batch: dict,
    num_cycles: int,
    *,
    chunk: int,
    tile_rows: int,
    device,
    flags: dict | None = None,
):
    """Tiled ``OpenFold3.run_trunk`` at inference.

    Args:
        comm: Communicator.
        model: Stock ``OpenFold3`` (``OpenFold3AllAtom(...).model``), eval mode.
        batch: Stock feature dict, batch size 1, from ``share_batch`` (the
            MSA is needed on rank 0 only).
        num_cycles: Trunk cycles (stock passes ``num_recycles + 1``).
        chunk: Channel chunk for triangle multiplication.
        tile_rows: Rows per tile for every op.
        device: Compute device.
        flags: Attention kernel flags (``tri_att.BACKENDS`` value).

    Returns:
        (s_input, s, z): ``[N, c_s_input]`` and ``[N, c_s]`` float32 on every
        rank (padding removed), and this rank's float32 pair panel over the
        padded partition.
    """
    n = batch["token_mask"].shape[-1]
    part = Partition(n, comm.size)
    rank, n_pad = comm.rank, part.n_pad
    kw = {"chunk": chunk, "tile_rows": tile_rows, "device": device, "flags": flags}

    s_input, s_init, z_init = input_embedder(
        comm,
        model.input_embedder,
        batch,
        part,
        rank,
        tile_rows=tile_rows,
        device=device,
    )
    dtype = s_init.dtype
    token_mask = _pad(batch["token_mask"][0].to(device, dtype), n_pad)
    mask = PairArray.empty(part, rank, (), dtype, device)
    mask.local.copy_(token_mask[mask.rows, None] * token_mask[None, :])
    tmpl = {
        k: _pad(v[0], n_pad, dim=1)
        for k, v in batch.items()
        if k.startswith("template_")
    }
    asym_id = _pad(batch["asym_id"][0].to(device), n_pad)

    s = torch.zeros_like(s_init)
    c_z = model.linear_z.weight.shape[0]
    z = PairArray.empty(part, rank, (c_z,), dtype, device)
    z.local.zero_()
    tiles = list(part.tiles(rank, tile_rows, n_pad))
    t0 = time.perf_counter()
    for cycle in range(num_cycles):
        for rows, cols in tiles:
            zt = z.tile(rows, cols)
            new = z_init(rows, cols) + model.linear_z(model.layer_norm_z(zt.to(device)))
            zt.copy_(new)
        template_embedder(comm, model.template_embedder, tmpl, asym_id, z, mask, **kw)

        m = msa_mask = None
        if rank == 0:
            m, msa_mask = model.msa_module_embedder(
                batch=batch, s_input=s_input[None, :n]
            )
            m, msa_mask = m[0], msa_mask[0].to(dtype)
        m = broadcast_from_root(comm, m, s_init)
        msa_mask = broadcast_from_root(comm, msa_mask, s_init)
        m, msa_mask = _pad(m, n_pad, dim=1), _pad(msa_mask, n_pad, dim=1)
        msa_module(comm, model.msa_module, m, msa_mask, z, mask, **kw)
        del m, msa_mask

        s = s_init + model.linear_s(model.layer_norm_s(s))
        s = pairformer_stack(comm, model.pairformer_stack, s, z, token_mask, mask, **kw)
        if rank == 0:
            el = time.perf_counter() - t0
            logger.info(
                "trunk cycle %d/%d done, %.0f s, ETA %.0f s",
                cycle + 1,
                num_cycles,
                el,
                el / (cycle + 1) * (num_cycles - cycle - 1),
            )

    z.local = z.local.float()
    return s_input[:n].float(), s[:n].float(), z
