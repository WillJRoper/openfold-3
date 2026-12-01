# SPDX-License-Identifier: Apache-2.0
"""Diffusion sampling (AF3 Algorithms 18-24), with the pair path tiled.

Stock ``SampleDiffusion`` (``core/model/structure/diffusion_module.py``) calls
``DiffusionModule`` 200 times. Its only N² inputs do not depend on the noise
level, so they are built once, tile by tile, here:

* the conditioned pair ``zc = transitions(linear_z(LN [z_trunk, relpos]))``
  (``DiffusionConditioning``), never stored whole;
* from zc, each transformer block's bias ``linear_z_b(LN zc)``, cached as
  ``[H, rows, n_pad]`` per rank;
* from zc, the atom encoder's pair term ``linear_z(LN zc)`` at the token pairs
  of the atom attention windows, and with it the encoder's whole ``cl`` and
  ``plm``, which are timestep-independent too.

Per step, atom-level work (augmentation, noise, encoder, decoder, update) runs
on rank 0 with stock modules, so rank 0 draws random numbers in exactly
stock's order. The token transformer is split by query rows: every rank
attends its rows against all keys with its cached bias rows, then the rows
are gathered.
"""

import logging
import os
import time

import torch

from openfold3.core.model.structure.augmentation import centre_random_augmentation
from openfold3.core.model.structure.pocket_constraints import _pocket_sampling_enabled
from openfold3.core.utils.atom_attention_block_utils import (
    convert_single_rep_to_blocks,
    get_block_indices,
    get_pair_atom_block_mask,
    get_query_block_padding,
)
from openfold3.core.utils.atomize_utils import (
    aggregate_atom_feat_to_tokens,
    aggregate_atom_feat_to_tokens_segmented,
    broadcast_token_feat_to_atoms,
    segmented_reduce_supported,
)
from openfold3.tiled.comm import Comm, broadcast_from_root, gather_rows
from openfold3.tiled.features import relpos_tile
from openfold3.tiled.model import token_vectors
from openfold3.tiled.store import PairArray

logger = logging.getLogger(__name__)


def pair_conditioning(
    dm, z: PairArray, mask: PairArray, tok: dict, *, tile_rows, device
):
    """Bias cache and atom pair panel from the trunk pair, one tile at a time.

    Args:
        dm: Stock ``DiffusionModule``.
        z: Trunk pair panel.
        mask: Pair mask panel.
        tok: Padded token vectors (``model.token_vectors``).
        tile_rows: Rows per tile.
        device: Compute device.

    Returns:
        (biases, atom_pair): one ``[H, rows, n_pad]`` tensor per transformer
        block, and the ``[rows, n_pad, c_atom_pair]`` panel of the encoder's
        ``linear_z(LN zc)``.
    """
    dc, dt = dm.diffusion_conditioning, dm.diffusion_transformer
    npe = dm.atom_attn_enc.noisy_position_embedder
    part, r0 = z.part, z.rows.start
    rows_n = z.local.shape[0]
    dtype = z.local.dtype
    heads = [b.attention_pair_bias.linear_z.weight.shape[0] for b in dt.blocks]
    where = _bias_tier(sum(heads) * rows_n * part.n_pad * dtype.itemsize, device)
    pin = where.type == "cpu" and torch.device(device).type == "cuda"
    biases = [
        torch.empty(h, rows_n, part.n_pad, dtype=dtype, device=where, pin_memory=pin)
        for h in heads
    ]
    c_ap = npe.linear_z.weight.shape[0]
    atom_pair = PairArray.empty(part, z.rank, (c_ap,), dtype, device)
    for rows, cols in part.tiles(z.rank, tile_rows, part.n_pad):
        zt = z.tile(rows, cols).to(device)
        rel = relpos_tile(tok, rows, cols, dc.max_relative_idx, dc.max_relative_chain)
        zc = dc.linear_z(dc.layer_norm_z(torch.cat([zt, rel.to(dtype)], dim=-1)))
        m = mask.tile(rows, cols).to(device)
        for layer in dc.transition_z:
            zc = zc + layer(zc, mask=m)
        atom_pair.tile(rows, cols).copy_(npe.linear_z(npe.layer_norm_z(zc)))
        ln = dt.layer_norm_z(zc)
        local = slice(rows.start - r0, rows.stop - r0)
        for blk, bias in zip(dt.blocks, biases, strict=True):
            bias[:, local, cols] = blk.attention_pair_bias.linear_z(ln).permute(2, 0, 1)
    return biases, atom_pair


def _bias_tier(nbytes: int, device) -> torch.device:
    """Device memory for the bias cache if it fits with headroom, else host.

    Host-tier biases are copied to the device one block at a time, each step,
    so a step costs one pass of the cache over the host-device link.
    # ponytail: free-memory check at run time only; no up-front memory plan.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return device
    free, _ = torch.cuda.mem_get_info(device)
    # Keep 25% of what is free for step activations and the confidence stage.
    # OF3_TILED_BIAS_HOST=1 forces the host tier (to test it at small sizes).
    if nbytes <= 0.75 * free and not os.environ.get("OF3_TILED_BIAS_HOST"):
        return device
    logger.info(
        "diffusion bias cache %.1f GiB > 75%% of free %.1f GiB: kept on host",
        nbytes / 2**30,
        free / 2**30,
    )
    return torch.device("cpu")


def atom_pair_blocks(comm: Comm, panel: PairArray, batch: dict, n_query, n_key):
    """Stock ``convert_pair_rep_to_blocks`` read from row panels.

    Each rank fills the window entries whose query token it owns; a sum over
    ranks assembles the band (O(N_atom x n_key) entries, not N²).

    Args:
        comm: Communicator.
        panel: ``[rows, n_pad, C]`` pair panel.
        batch: Atom features (``atom_to_token_index``, ``atom_mask``).
        n_query: Atom query block height.
        n_key: Atom key block width.

    Returns:
        ``[1, n_blocks, n_query, n_key, C]`` on every rank.
    """
    a2t, atom_mask = batch["atom_to_token_index"], batch["atom_mask"]
    dev = panel.local.device
    a2t, atom_mask = a2t.to(dev), atom_mask.to(dev)
    n_atom = a2t.shape[-1]
    n_blocks = -(-n_atom // n_query)
    pad_q = get_query_block_padding(n_atom=n_atom, n_query=n_query)
    q_idx = torch.nn.functional.pad(a2t, (0, pad_q), value=0.0)
    q_idx = q_idx.reshape(1, n_blocks, n_query).long()
    key_blocks, invalid = get_block_indices(
        atom_mask=atom_mask, n_query=n_query, n_key=n_key, device=dev
    )
    k_idx = torch.gather(a2t.reshape(1, n_atom), 1, key_blocks.reshape(1, -1).long())
    k_idx = k_idx.reshape(1, n_blocks, n_key)
    invalid = invalid.reshape(1, n_blocks, n_key)

    rows = panel.rows
    own = (q_idx >= rows.start) & (q_idx < rows.stop)
    local_q = (q_idx - rows.start).clamp(0, panel.local.shape[0] - 1)
    plm = panel.local[local_q.unsqueeze(-1), k_idx.unsqueeze(-2)]
    plm = plm * own[..., None, None]
    plm = torch.stack(comm.all_gather(plm.contiguous())).sum(0)
    # ponytail: all_gather + sum (P band copies, ~0.8 GB each at 1e5 atoms);
    # an all_reduce in Comm would avoid the P-fold transient.

    plm.masked_fill_(invalid[..., None, :, None].expand_as(plm), 0)
    pair_mask = get_pair_atom_block_mask(
        atom_mask=atom_mask,
        num_blocks=n_blocks,
        n_query=n_query,
        n_key=n_key,
        pad_len_right_q=pad_q,
        key_block_idxs=key_blocks,
        invalid_mask=invalid,
    )
    return plm * pair_mask.unsqueeze(-1)


def atom_conditioning(enc, batch: dict, s_trunk, band):
    """The diffusion encoder's ``cl`` and ``plm`` (``get_atom_reps`` minus rl).

    Args:
        enc: Stock diffusion ``AtomAttentionEncoder``.
        batch: Atom features.
        s_trunk: ``[1, N, c_s]`` trunk single.
        band: ``atom_pair_blocks`` of the encoder's ``linear_z(LN zc)``.

    Returns:
        (cl, plm) as stock computes them at every step.
    """
    npe = enc.noisy_position_embedder
    cl, plm = enc.ref_atom_feature_embedder(
        batch=batch, n_query=enc.n_query, n_key=enc.n_key
    )
    cl = cl + broadcast_token_feat_to_atoms(
        token_mask=batch["token_mask"],
        num_atoms_per_token=batch["num_atoms_per_token"],
        token_feat=npe.linear_s(npe.layer_norm_s(s_trunk)),
        token_dim=-2,
    )
    plm = plm + band
    cl_l, cl_m, atom_mask = convert_single_rep_to_blocks(
        ql=cl, n_query=enc.n_query, n_key=enc.n_key, atom_mask=batch["atom_mask"]
    )
    cl_lm = (
        enc.linear_l(enc.relu(cl_l.unsqueeze(-2)))
        + enc.linear_m(enc.relu(cl_m.unsqueeze(-3)))
    ) * atom_mask.unsqueeze(-1)
    plm = plm + cl_lm
    plm = plm + enc.pair_mlp(plm)
    return cl, plm * atom_mask.unsqueeze(-1)


def _encode(enc, batch, cl, plm, rl):
    """Stock ``AtomAttentionEncoder.forward`` from cached ``cl`` and ``plm``."""
    atom_mask = batch["atom_mask"]
    ql = cl + enc.noisy_position_embedder.linear_r(rl)
    ql = enc.atom_transformer(
        a=ql, s=cl, z=plm, mask=atom_mask, use_high_precision_attention=True
    )
    ql = ql * atom_mask.unsqueeze(-1)
    if segmented_reduce_supported(atom_mask.device):
        ai = aggregate_atom_feat_to_tokens_segmented(
            batch["num_atoms_per_token"], atom_mask, enc.linear_q(ql)
        )
    else:
        ai = aggregate_atom_feat_to_tokens(
            batch["token_mask"],
            batch["atom_to_token_index"],
            atom_mask,
            enc.linear_q(ql),
            -2,
            "mean",
        )
    return ai, ql


def _single_conditioning(dc, t, s_input, s_trunk, token_mask):
    """``DiffusionConditioning``'s single path (pair path: ``pair_conditioning``)."""
    si = dc.linear_s(dc.layer_norm_s(torch.cat([s_trunk, s_input], dim=-1)))
    n = dc.fourier_emb((0.25 * torch.log(t / dc.sigma_data)).unsqueeze(-1))
    si = si + dc.linear_n(dc.layer_norm_n(n)).unsqueeze(-2)
    for layer in dc.transition_s:
        si = si + layer(si, mask=token_mask)
    return si


def _transformer(comm: Comm, dt, part, a, s, token_mask, biases, tile_rows):
    """``DiffusionTransformer`` with each rank attending its query rows.

    Queries go ``tile_rows`` at a time, so the fp32 scores are
    ``[S, H, tile_rows, n_pad]``, not ``[S, H, rows, n_pad]``.

    Args:
        a: ``[1, S, n_pad, c_token]`` replicated.
        s: ``[1, n_pad, c_s]`` conditioned single, replicated.
        token_mask: ``[1, n_pad]``.
        biases: Per-block ``[H, rows, n_pad]`` from ``pair_conditioning``.
        tile_rows: Query rows per attention call.
    """
    rows = part.rows(comm.rank)
    for blk, bias in zip(dt.blocks, biases, strict=True):
        apb = blk.attention_pair_bias
        x = apb.layer_norm_a(a, s)
        mask = token_mask.expand(*x.shape[:-2], -1)
        mask_bias = (apb.inf * (mask - 1))[..., None, None, :]
        q = x[..., rows, :]
        o = torch.cat(
            [
                apb.mha(
                    q_x=q[..., lo : lo + tile_rows, :],
                    kv_x=x,
                    biases=[
                        mask_bias,
                        bias[None, :, lo : lo + tile_rows].to(
                            x.device, non_blocking=True
                        ),
                    ],
                    use_high_precision=True,
                )
                for lo in range(0, max(bias.shape[1], 1), tile_rows)
            ],
            dim=-2,
        )
        o = gather_rows(comm, part, o.movedim(-2, 0).contiguous()).movedim(0, -2)
        a = a + torch.sigmoid(apb.linear_ada_out(s)) * o
        a = a + blk.conditioned_transition(a=a, s=s, mask=token_mask)
    return a


def sample_diffusion(
    comm: Comm,
    model,
    batch: dict,
    s_input,
    s_trunk,
    z: PairArray,
    noise_schedule,
    n_samples: int,
    *,
    tile_rows: int,
    device,
):
    """Tiled ``SampleDiffusion.forward`` at inference (no pocket sampling).

    Call under ``torch.no_grad()`` and fp32 autocast, as stock ``_rollout`` does.

    Args:
        comm: Communicator.
        model: Stock ``OpenFold3``.
        batch: Features; atom features needed on rank 0 only.
        s_input: ``[N, c_s_input]`` from the trunk, replicated.
        s_trunk: ``[N, c_s]`` from the trunk, replicated.
        z: Trunk pair panel.
        noise_schedule: Stock ``create_noise_schedule`` output.
        n_samples: Diffusion samples.
        tile_rows: Rows per tile.
        device: Compute device.

    Returns:
        ``[1, n_samples, N_atom, 3]`` positions on every rank.
    """
    sd = model.sample_diffusion
    dm = sd.diffusion_module
    if _pocket_sampling_enabled(batch):
        raise NotImplementedError("pocket sampling is not supported by tiled runs")
    part, rank = z.part, comm.rank
    n, n_pad = s_trunk.shape[0], part.n_pad
    dtype = s_trunk.dtype
    token_mask = torch.zeros(1, n_pad, dtype=dtype, device=device)
    token_mask[0, :n] = batch["token_mask"][0].to(device, dtype)
    mask = PairArray.empty(part, rank, (), dtype, device)
    mask.local.copy_(token_mask[0, mask.rows, None] * token_mask[0, None, :])
    tok = token_vectors(batch, n_pad, device)
    biases, atom_pair = pair_conditioning(
        dm, z, mask, tok, tile_rows=tile_rows, device=device
    )
    enc = dm.atom_attn_enc
    if rank == 0:
        abatch = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()
        }
    band = atom_pair_blocks(
        comm, atom_pair, abatch if rank == 0 else batch, enc.n_query, enc.n_key
    )
    del atom_pair, mask
    if torch.device(device).type == "cuda":
        # z is next read tile by tile (confidence); host-pinned frees a c_z
        # panel (20 GB per rank at 12.5k tokens, P = 4) for the bias cache.
        z.local = z.local.to("cpu").pin_memory()
    pad = torch.zeros(n_pad - n, device=device, dtype=dtype)
    s_in = torch.cat([s_input.to(device), pad[:, None].expand(-1, s_input.shape[1])])
    s_tr = torch.cat([s_trunk.to(device), pad[:, None].expand(-1, s_trunk.shape[1])])

    xl = cl = plm = atom_mask = None
    if rank == 0:
        cl, plm = atom_conditioning(enc, abatch, s_trunk[None].to(device), band)
        atom_mask = abatch["atom_mask"]
        xl = noise_schedule[0] * torch.randn(
            (1, n_samples, atom_mask.shape[-1], 3),
            device=atom_mask.device,
            dtype=atom_mask.dtype,
        )
    del band
    sigma = dm.sigma_data
    steps, t0 = len(noise_schedule) - 1, time.perf_counter()
    for tau, c_tau in enumerate(noise_schedule[1:]):
        gamma = sd.gamma_0 if c_tau > sd.gamma_min else 0
        t = noise_schedule[tau] * (gamma + 1)
        ai = None
        if rank == 0:  # stock _sample_rollout, then DiffusionModule.forward
            xl = centre_random_augmentation(xl=xl, atom_mask=atom_mask)
            noise = sd.noise_scale * torch.sqrt(t**2 - noise_schedule[tau] ** 2)
            xl_noisy = xl + noise * torch.randn_like(xl)
            x_in = xl_noisy * atom_mask[..., None]  # inside DiffusionModule only
            rl = x_in / torch.sqrt(t[..., None, None] ** 2 + sigma**2)
            ai, ql = _encode(enc, abatch, cl, plm, rl)
        ai = broadcast_from_root(comm, ai, s_tr)
        a = torch.cat([ai, ai.new_zeros(*ai.shape[:-2], n_pad - n, ai.shape[-1])], -2)
        si = _single_conditioning(
            dm.diffusion_conditioning, t.to(device), s_in[None], s_tr[None], token_mask
        )
        a = a + dm.linear_s(dm.layer_norm_s(si))
        a = _transformer(
            comm, dm.diffusion_transformer, part, a, si, token_mask, biases, tile_rows
        )
        a = dm.layer_norm_a(a)[..., :n, :]
        if rank == 0:
            rl_update = dm.atom_attn_dec(
                batch=abatch,
                ai=a,
                ql=ql,
                cl=cl,
                plm=plm,
                use_high_precision_attention=True,
            )
            tt = t[..., None, None]
            xl_den = (
                sigma**2 / (sigma**2 + tt**2) * x_in
                + sigma * tt / torch.sqrt(sigma**2 + tt**2) * rl_update
            ) * atom_mask[..., None]
            delta = (xl_noisy - xl_den) / t
            xl = xl_noisy + sd.step_scale * (c_tau - t) * delta
            if (tau + 1) % 20 == 0 or tau + 1 == steps:
                el = time.perf_counter() - t0
                logger.info(
                    "diffusion step %d/%d, %.0f s, ETA %.0f s",
                    tau + 1,
                    steps,
                    el,
                    el / (tau + 1) * (steps - tau - 1),
                )
    return broadcast_from_root(comm, xl, s_tr)
