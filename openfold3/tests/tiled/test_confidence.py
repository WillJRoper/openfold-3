# SPDX-License-Identifier: Apache-2.0
"""Tiled confidence heads and scores match stock (plan T7).

Stock ``aux_heads`` + ``get_confidence_scores`` against ``tiled.confidence``:
reduced OF3 with random weights (``test_trunk``), random trunk outputs and
positions, fp64 on CPU, 1-4 ranks. Disorder needs a biotite AtomArray, so a
stand-in replaces it in both paths.
"""

import pytest
import torch

from openfold3.core.metrics import sample_ranking
from openfold3.core.metrics.aggregate_confidence_ranking import get_confidence_scores
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tests.tiled.test_trunk import _batch, _model
from openfold3.tiled.confidence import confidence
from openfold3.tiled.layout import Partition
from openfold3.tiled.model import share_batch
from openfold3.tiled.store import PairArray


def _disorder(batch, outputs, disorder_threshold):
    return outputs["atom_positions_predicted"][..., 0].mean(-1).tanh()


def _leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def _run(comm, n, samples, tile_rows):
    sample_ranking.compute_disorder = _disorder
    model, batch = _model(), _batch(n, n_msa=9, n_templ=2)
    batch["atom_array"] = [None]
    g = torch.Generator().manual_seed(6)
    c_in = model.input_embedder.linear_s.weight.shape[1]
    c_s = model.layer_norm_s.weight.shape[0]
    c_z = model.layer_norm_z.weight.shape[0]
    n_atom = batch["atom_mask"].shape[-1]
    s_input = torch.randn(n, c_in, generator=g, dtype=torch.float64)
    s = torch.randn(n, c_s, generator=g, dtype=torch.float64)
    z = torch.randn(n, n, c_z, generator=g, dtype=torch.float64)
    x = 6 * torch.randn(1, samples, n_atom, 3, generator=g, dtype=torch.float64)
    with torch.no_grad():
        # As stock OpenFold3.forward: a sample dim on the batch and trunk outputs.
        b2 = {k: v.unsqueeze(1) if torch.is_tensor(v) else v for k, v in batch.items()}
        out = {
            "si_trunk": s[None, None],
            "zij_trunk": z[None, None],
            "atom_positions_predicted": x,
        }
        out.update(
            model.aux_heads(
                batch=b2,
                si_input=s_input[None, None],
                output=out,
                use_zij_trunk_embedding=True,
                inplace_safe=True,
                _mask_trans=True,
            )
        )
        want = get_confidence_scores(batch=b2, outputs=out, config=model.config)
        mine = share_batch(comm, batch if comm.rank == 0 else None)
        if comm.rank == 0:
            mine = dict(mine, atom_array=[None])
        part = Partition(n, comm.size)
        z_pad = torch.zeros(part.n_pad, part.n_pad, c_z, dtype=torch.float64)
        z_pad[:n, :n] = z
        zp = PairArray.from_full(z_pad, part, comm.rank)
        res = confidence(
            comm,
            model,
            mine,
            s_input,
            s,
            zp,
            x,
            chunk=8,
            tile_rows=tile_rows,
            device="cpu",
        )
    if comm.rank != 0:
        assert res is None
        return
    got, _ = res
    want, got = dict(_leaves(want)), dict(_leaves(got))
    assert set(got) == set(want), set(got) ^ set(want)
    for k, w in want.items():
        torch.testing.assert_close(
            got[k].to(w.dtype),
            w,
            rtol=1e-9,
            atol=1e-9 * max(1.0, w.abs().max().item()),
            msg=lambda m, k=k: f"{k}: {m}",
        )


@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize("n, samples, tile_rows", [(29, 1, 5), (40, 2, 16)])
def test_confidence_matches_stock(world, n, samples, tile_rows):
    run_ranks(world, _run, n, samples, tile_rows)
