# SPDX-License-Identifier: Apache-2.0
"""Tiled diffusion sampling matches stock ``SampleDiffusion`` (plan T6).

Reduced OF3 with randomised weights (as ``test_trunk``), random trunk outputs,
fp64 on CPU, 1-4 ranks, a few steps. Rank 0 makes stock's random draws in
stock's order, so the same seed gives the same noise without a replay hook.
"""

import pytest
import torch

from openfold3.core.model.structure.diffusion_module import create_noise_schedule
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tests.tiled.test_trunk import _batch, _model
from openfold3.tiled.diffusion import sample_diffusion
from openfold3.tiled.layout import Partition
from openfold3.tiled.model import share_batch
from openfold3.tiled.store import PairArray


def _run(comm, n, steps, samples, tile_rows):
    model, batch = _model(), _batch(n, n_msa=9, n_templ=2)
    batch["atom_mask"][..., -5:] = 0  # padded atoms (stock masks a copy only)
    g = torch.Generator().manual_seed(4)
    c_in = model.input_embedder.linear_s.weight.shape[1]
    c_s = model.layer_norm_s.weight.shape[0]
    c_z = model.layer_norm_z.weight.shape[0]
    s_input = torch.randn(n, c_in, generator=g, dtype=torch.float64)
    s = torch.randn(n, c_s, generator=g, dtype=torch.float64)
    z = torch.randn(n, n, c_z, generator=g, dtype=torch.float64)
    sched = create_noise_schedule(
        no_rollout_steps=steps,
        **model.config.architecture.noise_schedule,
        dtype=torch.float64,
        device="cpu",
    )
    with torch.no_grad():
        torch.manual_seed(3)
        want = model.sample_diffusion(
            batch=batch,
            si_input=s_input[None],
            si_trunk=s[None],
            zij_trunk=z[None],
            noise_schedule=sched,
            no_rollout_samples=samples,
            use_conditioning=True,
            use_high_precision_attention=True,
            _mask_trans=True,
        )
        mine = share_batch(comm, batch if comm.rank == 0 else None)
        part = Partition(n, comm.size)
        z_pad = torch.zeros(part.n_pad, part.n_pad, c_z, dtype=torch.float64)
        z_pad[:n, :n] = z
        zp = PairArray.from_full(z_pad, part, comm.rank)
        torch.manual_seed(3)
        got = sample_diffusion(
            comm,
            model,
            mine,
            s_input,
            s,
            zp,
            sched,
            samples,
            tile_rows=tile_rows,
            device="cpu",
        )
    torch.testing.assert_close(
        got, want, rtol=1e-9, atol=1e-9 * want.abs().max().item()
    )
    for other in comm.all_gather(got.contiguous()):
        torch.testing.assert_close(other, got, rtol=0, atol=0)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "n, steps, samples, tile_rows", [(29, 1, 1, 5), (40, 3, 2, 16)]
)
def test_sample_diffusion_matches_stock(world, n, steps, samples, tile_rows):
    run_ranks(world, _run, n, steps, samples, tile_rows)
