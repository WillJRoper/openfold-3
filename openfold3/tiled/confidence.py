# SPDX-License-Identifier: Apache-2.0
"""Confidence heads and scores (AF3 SI §5.9), with the pair path tiled.

Stock ``AuxiliaryHeadsAllAtom`` and ``get_confidence_scores``
(``core/model/heads/head_modules.py``, ``core/metrics/``) hold every sample's
pair logits at once (N² x 64 each). Here samples are streamed, one 4-block
Pairformer each, and the pair heads are reduced where they are computed:

* PAE and PDE: expected values per tile (N² per sample, gathered to rank 0);
  PDE and the distogram are symmetrised by a panel transpose.
* pTM / ipTM / chain pTM / chain-pair ipTM: every token set stock scores is a
  union of chains (within the token mask), so each owner sums the PAE bin
  probabilities over each chain's columns, ``S[i, chain, bin]``, and rank 0
  applies each set's bin weights to S exactly as ``compute_ptm`` does.
* gPDE: owners sum contact x pde and contact.

Token- and atom-level scores (pLDDT, has_frame, has_clash, disorder) run on
rank 0 with stock functions, one sample at a time.
"""

import torch

from openfold3.core.metrics import sample_ranking
from openfold3.core.metrics.confidence import get_bin_centers, probs_to_expected_error
from openfold3.core.utils.atomize_utils import (
    broadcast_token_feat_to_atoms,
    get_token_frame_atoms,
    get_token_representative_atoms,
)
from openfold3.tiled.comm import Comm, broadcast_from_root, gather_rows, transpose
from openfold3.tiled.ops.pairformer import pairformer_stack
from openfold3.tiled.store import PairArray


def _symmetric_logits(comm: Comm, fn, z: PairArray, tile_rows, device):
    """Panel of ``L + Lᵀ`` for ``L = fn(z)`` (stock PDE and distogram heads)."""
    part = z.part
    out = None
    for rows, cols in part.tiles(z.rank, tile_rows, part.n_pad):
        lt = fn(z.tile(rows, cols).to(device))
        if out is None:
            out = PairArray.empty(part, z.rank, lt.shape[2:], lt.dtype, device)
        out.tile(rows, cols).copy_(lt)
    out.local += transpose(comm, part, out.local)
    # ponytail: holds L and Lᵀ whole (2 x N² x 64 / P); transpose in column
    # blocks if this panel is ever the peak.
    return out


def _by_rows(fn, panel, rows):
    """``fn`` over row blocks of ``panel`` (softmax temporaries stay a tile)."""
    return torch.cat([fn(panel[i : i + rows]) for i in range(0, panel.shape[0], rows)])


def _ptm(
    sums, n_chain_tokens, has_frame, mask_i, asym, chains, interface, kw, eps=1e-8
):
    """Stock ``compute_ptm`` from per-chain bin sums.

    Args:
        sums: ``[S, N, C, B]``: sum over j in chain c (token-masked) of the
            PAE bin probabilities p_ijb.
        n_chain_tokens: ``[C]`` token-masked tokens per chain.
        has_frame: ``[S, N]``.
        mask_i: ``[N]`` bool, the token set D (a union of chains).
        asym: ``[N]`` chain of each token.
        chains: ``[C]`` chain ids, in the order of ``sums``.
        interface: ipTM (other chains only) rather than pTM.
        kw: ``bin_min``, ``bin_max``, ``no_bins``.
    """
    dtype = sums.dtype
    in_d = torch.stack([(mask_i & (asym == c)).any() for c in chains])
    n_d = mask_i.sum().clamp_min(1).to(dtype)
    clipped = torch.maximum(n_d, torch.tensor(19.0, device=sums.device, dtype=dtype))
    d0 = 1.24 * (clipped - 15.0).clamp_min(0).pow(1.0 / 3.0) - 1.8
    centers = get_bin_centers(
        kw["bin_min"], kw["bin_max"], kw["no_bins"], sums.device, dtype
    )
    t = (sums * (1.0 / (1.0 + (centers / d0) ** 2))).sum(-1) * in_d  # [S, N, C]
    if interface:
        other = asym[:, None] != chains[None, :]  # [N, C]
        tm = (t * other).sum(-1) / (other * in_d * n_chain_tokens).sum(-1).clamp_min(
            eps
        )
    else:
        tm = t.sum(-1) / n_d
    tm = tm[:, mask_i].masked_fill(~has_frame[:, mask_i].bool(), 0.0)
    return tm.max(dim=-1).values


def _ranking_scores(batch1, sums, n_chain_tokens, chains, has_frame, x, cfg):
    """Stock full-complex, chain pTM and chain-pair ipTM scores from sums."""
    kw = dict(cfg.confidence.ptm)
    token_mask = batch1["token_mask"].bool()
    asym = batch1["asym_id"].long()

    def ptm(mask_i, interface):
        return _ptm(
            sums, n_chain_tokens, has_frame, mask_i, asym, chains, interface, kw
        )

    w = cfg.confidence.sample_ranking.full_complex
    out = {"iptm": ptm(token_mask, True), "ptm": ptm(token_mask, False)}
    is_polymer = batch1["is_protein"] | batch1["is_rna"] | batch1["is_dna"]
    atomize = lambda f: broadcast_token_feat_to_atoms(  # noqa: E731
        batch1["token_mask"], batch1["num_atoms_per_token"], f
    )
    out["has_clash"] = sample_ranking.compute_has_clash(
        asym_id=atomize(batch1["asym_id"]),
        atom_positions_predicted=x,
        atom_mask=batch1["atom_mask"].bool(),
        is_polymer=atomize(is_polymer).bool(),
    )
    if torch.any(batch1["is_protein"]):
        out["disorder"] = sample_ranking.compute_disorder(
            batch=batch1,
            outputs={"atom_positions_predicted": x},
            disorder_threshold=w.get("disorder_threshold", 0.581),
        )
    else:
        out["disorder"] = torch.zeros(x.shape[:-2], device=x.device, dtype=x.dtype)
    out["sample_ranking_score"] = (
        w.iptm_weight * out["iptm"]
        + w.ptm_weight * out["ptm"]
        + w.disorder_weight * out["disorder"]
        - w.has_clash_weight * out["has_clash"]
    )

    if cfg.confidence.sample_ranking.chain_ptm.enabled:
        out["chain_ptm"] = {
            int(c): ptm(token_mask & (asym == c), False) for c in chains
        }
    if cfg.confidence.sample_ranking.chain_pair_iptm.enabled:
        out.update(_chain_pair(batch1, ptm, chains, has_frame, sums.dtype))
    return out


def _chain_pair(batch1, ptm, chains, has_frame, dtype):
    """Stock ``compute_chain_pair_iptm``, with ``compute_ptm`` replaced by sums."""
    token_mask = batch1["token_mask"].bool()
    asym = batch1["asym_id"].long()
    is_ligand = batch1["is_ligand"].bool()
    masks = [(asym == c) & token_mask for c in chains]
    n_c, n_s = len(chains), has_frame.shape[0]
    pair = torch.zeros((n_s, n_c, n_c), device=has_frame.device, dtype=dtype)
    for i in range(n_c):
        for j in range(i + 1, n_c):
            pair[:, i, j] = pair[:, j, i] = ptm(masks[i] | masks[j], True)
    chain_frame = torch.stack([(m & has_frame).any(dim=-1) for m in masks], dim=-1)
    lig = [(m & is_ligand).sum() * 2 >= m.sum() for m in masks]
    mean = torch.zeros((n_s, n_c), device=pair.device, dtype=pair.dtype)
    for i in range(n_c):
        v, m = [], []
        for j in range(n_c):
            if j != i:
                v += [pair[:, i, j], pair[:, j, i]]
                m += [chain_frame[:, i], chain_frame[:, j]]
        if v:
            vt, mt = torch.stack(v, -1), torch.stack(m, -1).to(pair.dtype)
            mean[:, i] = (vt * mt).sum(-1) / mt.sum(-1).clamp(min=1)
    cp, bespoke = {}, {}
    for i in range(n_c):
        for j in range(i + 1, n_c):
            key = f"({chains[i].item()},{chains[j].item()})"
            cp[key] = pair[:, i, j]
            if lig[i]:
                bespoke[key] = mean[:, i]
            elif lig[j]:
                bespoke[key] = mean[:, j]
            else:
                bespoke[key] = 0.5 * (mean[:, i] + mean[:, j])
    return {"chain_pair_iptm": cp, "bespoke_iptm": bespoke}


def confidence(
    comm: Comm,
    model,
    batch: dict,
    s_input,
    s,
    z: PairArray,
    positions,
    *,
    chunk: int,
    tile_rows: int,
    device,
    flags: dict | None = None,
):
    """Tiled ``aux_heads`` + ``get_confidence_scores`` at inference.

    Args:
        comm: Communicator.
        model: Stock ``OpenFold3``.
        batch: Features (atom features and ``atom_array`` on rank 0).
        s_input: ``[N, c_s_input]`` trunk input embedding.
        s: ``[N, c_s]`` trunk single.
        z: Trunk pair panel.
        positions: ``[1, S, N_atom, 3]`` sampled positions.
        chunk, tile_rows, device, flags: As for the trunk.

    Returns:
        On rank 0, stock's ``confidence_scores`` (leading batch dim 1) and the
        pLDDT logits; None elsewhere.
    """
    heads, cfg = model.aux_heads, model.config
    pe = heads.pairformer_embedding
    part, rank = z.part, comm.rank
    n, n_pad = s.shape[0], part.n_pad
    dtype = z.local.dtype
    token_mask = torch.zeros(n_pad, dtype=dtype, device=device)
    token_mask[:n] = batch["token_mask"][0].to(device, dtype)
    mask = PairArray.empty(part, rank, (), dtype, device)
    mask.local.copy_(token_mask[mask.rows, None] * token_mask[None, :])
    pad = lambda t: torch.cat([t, t.new_zeros(n_pad - n, *t.shape[1:])])  # noqa: E731
    s_input, s = pad(s_input.to(device, dtype)), pad(s.to(device, dtype))
    asym = pad(batch["asym_id"][0].to(device).long())
    chains = torch.unique(batch["asym_id"][0].to(device).long())
    in_chain = (asym[:, None] == chains[None, :]) * token_mask[:, None].bool()
    in_chain = in_chain.to(dtype)  # [n_pad, C]
    valid = torch.zeros(n_pad, dtype=torch.bool, device=device)
    valid[:n] = True
    rows = z.rows
    vr = valid[rows]

    dist = heads.distogram
    bins_8 = torch.linspace(**_dg(cfg), device=device)[1:] <= 8.0
    dg = _symmetric_logits(comm, dist.linear, z, tile_rows, device)
    contact = _by_rows(
        lambda t: torch.softmax(t, dim=-1)[..., bins_8].sum(-1), dg.local, tile_rows
    )  # [rows, n_pad]
    del dg

    x_rep = None
    if rank == 0:
        # Stock helpers see OpenFold3.forward's batch: a sample dim after the batch dim.
        b1 = {
            k: v.to(device).unsqueeze(1) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        x_rep, _ = get_token_representative_atoms(
            batch=b1, x=positions.to(device, dtype), atom_mask=b1["atom_mask"]
        )  # [1, S, N, 3]
    x_rep = broadcast_from_root(comm, x_rep, s)[0]
    n_samples = x_rep.shape[0]

    bins = torch.linspace(pe.min_bin, pe.max_bin, pe.no_bin, device=device, dtype=dtype)
    sq = bins**2
    upper = torch.cat([sq[1:], sq.new_tensor([pe.inf])])
    zi, zj = pe.linear_i(s_input), pe.linear_j(s_input)
    pae_cfg, pde_cfg = cfg.confidence.pae, cfg.confidence.pde
    s_out, pae, pde, sums, gpde = [], [], [], [], []
    for k in range(n_samples):
        xk = pad(x_rep[k])
        zk = PairArray.empty(part, rank, z.local.shape[2:], dtype, device)
        for r, c in part.tiles(rank, tile_rows, n_pad):
            d = ((xk[r, None] - xk[None, c]) ** 2).sum(-1, keepdim=True)
            d = ((d > sq) * (d < upper)).to(dtype)
            t = z.tile(r, c).to(device) + zi[r, None] + zj[None, c]
            zk.tile(r, c).copy_(t + pe.linear_distance(d))
        sk = pairformer_stack(
            comm,
            pe.pairformer_stack,
            s.clone(),
            zk,
            token_mask,
            mask,
            chunk=chunk,
            tile_rows=tile_rows,
            device=device,
            flags=flags,
        )
        s_out.append(sk[:n])

        pdl = _symmetric_logits(
            comm,
            lambda t: heads.pde.linear(heads.pde.layer_norm(t)),
            zk,
            tile_rows,
            device,
        )
        pde_k = _by_rows(
            lambda t: probs_to_expected_error(torch.softmax(t, -1), **pde_cfg),
            pdl.local,
            tile_rows,
        )
        del pdl
        w = contact * vr[:, None] * valid[None, :]
        num_den = torch.stack([(w * pde_k).sum(), w.sum()])
        pae_k = torch.empty(rows.stop - rows.start, n_pad, device=device, dtype=dtype)
        sum_k = torch.zeros(
            rows.stop - rows.start,
            len(chains),
            heads.pae.c_out,
            device=device,
            dtype=dtype,
        )
        for r, c in part.tiles(rank, tile_rows, n_pad):
            p = torch.softmax(heads.pae._compute_logits(zk.tile(r, c)), -1)
            lr = slice(r.start - rows.start, r.stop - rows.start)
            pae_k[lr] = probs_to_expected_error(p, **pae_cfg)
            sum_k[lr] += torch.einsum("rjb,jc->rcb", p, in_chain[c])
        del zk
        # Collective on every rank, but only rank 0 keeps the N² results.
        full = [gather_rows(comm, part, t) for t in (pae_k, pde_k, sum_k)]
        if rank == 0:
            pae.append(full[0][:n, :n])
            pde.append(full[1][:n, :n])
            sums.append(full[2][:n])
        del full
        gpde.append(torch.stack(comm.all_gather(num_den)).sum(0))

    if rank != 0:
        return None
    si = torch.stack(s_out)[None]  # [1, S, N, c_s]
    mapm = broadcast_token_feat_to_atoms(
        token_mask=b1["token_mask"],
        num_atoms_per_token=b1["num_atoms_per_token"],
        token_feat=b1["token_mask"],
        max_num_atoms_per_token=heads.max_atoms_per_token,
    ).expand((*positions.shape[:-2], -1))
    plddt_logits = heads.plddt(s=si, max_atom_per_token_mask=mapm)
    scores = {
        "plddt": probs_to_expected_error(
            torch.softmax(plddt_logits, -1), **cfg.confidence.plddt
        )
        * 100.0,
        "pde": torch.stack(pde)[None],
        "pae": torch.stack(pae)[None],
        "gpde": torch.stack([g[0] / (g[1] + 1e-8) for g in gpde])[None],
    }
    batch1 = {k: v[0, 0] if torch.is_tensor(v) else v for k, v in b1.items()}
    batch1["atom_array"] = b1["atom_array"][0] if "atom_array" in b1 else None
    x = positions[0].to(device, dtype)
    has_frame = torch.cat(
        [
            get_token_frame_atoms(
                batch=batch1, x=x[k : k + 1], atom_mask=batch1["atom_mask"]
            )[1]
            for k in range(n_samples)
        ]
    ).bool()
    n_chain_tokens = in_chain[:n].sum(0)
    ranked = _ranking_scores(
        batch1, torch.stack(sums), n_chain_tokens, chains, has_frame, x, cfg
    )
    for key, v in ranked.items():
        scores[key] = (
            {kk: vv[None] for kk, vv in v.items()} if isinstance(v, dict) else v[None]
        )
    return scores, plddt_logits


def _dg(cfg):
    d = cfg.confidence.distogram
    return {"start": d.bin_min, "end": d.bin_max, "steps": d.no_bins + 1}
