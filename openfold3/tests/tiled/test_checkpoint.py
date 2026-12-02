# SPDX-License-Identifier: Apache-2.0
"""Kill-and-resume matches an uninterrupted run.

Each run is a fresh set of processes, as after a killed job. Same rank count:
bitwise. Different rank count: within fp64 rounding.
"""

import pytest
import torch

from openfold3.core.metrics import sample_ranking
from openfold3.core.model.structure.diffusion_module import create_noise_schedule
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tests.tiled.test_confidence import _disorder
from openfold3.tests.tiled.test_trunk import _batch, _model
from openfold3.tiled.comm import SingleComm
from openfold3.tiled.model import share_batch
from openfold3.tiled.predict import predict


def _job(comm, n, ckpt, stop_after, out, cycles=1):
    sample_ranking.compute_disorder = _disorder  # needs an AtomArray
    model, batch = _model(), _batch(n, n_msa=9, n_templ=2)
    batch["atom_array"] = [None]
    sched = create_noise_schedule(
        no_rollout_steps=2,
        **model.config.architecture.noise_schedule,
        dtype=torch.float64,
        device="cpu",
    )
    mine = share_batch(comm, batch if comm.rank == 0 else None)
    if comm.rank == 0:
        mine = dict(mine, atom_array=[None])
    torch.manual_seed(5)
    res = predict(
        comm,
        model,
        mine,
        num_cycles=cycles,
        noise_schedule=sched,
        n_samples=2,
        chunk=8,
        tile_rows=8,
        device="cpu",
        ckpt=ckpt,
        stop_after=stop_after,
    )
    if res is not None:
        z = res["z"].gather_full(comm)
        if comm.rank == 0:
            torch.save({"z": z, "s": res["s"], "x": res["positions"]}, out)


@pytest.mark.parametrize("before, after", [(2, 2), (2, 3), (3, 1)])
def test_resume_matches_uninterrupted(tmp_path, before, after):
    n = 29
    run_ranks(before, _job, n, None, None, tmp_path / "ref.pt")
    ckpt = tmp_path / "ckpt"
    run_ranks(before, _job, n, ckpt, "trunk", None)
    assert not (ckpt / "diffusion.done").exists()
    run_ranks(after, _job, n, ckpt, None, tmp_path / "resumed.pt")
    ref, got = torch.load(tmp_path / "ref.pt"), torch.load(tmp_path / "resumed.pt")
    tol = 0 if before == after else 1e-9
    for k in ("z", "s", "x"):
        torch.testing.assert_close(
            got[k], ref[k], rtol=tol, atol=tol * ref[k].abs().max().item()
        )
    # A finished run reloads both stages and returns the same positions.
    run_ranks(after, _job, n, ckpt, None, tmp_path / "again.pt")
    torch.testing.assert_close(
        torch.load(tmp_path / "again.pt")["x"], got["x"], rtol=0, atol=0
    )


def test_stale_checkpoint_refused(tmp_path):
    ckpt = tmp_path / "ckpt"
    run_ranks(1, _job, 29, ckpt, "trunk", None)
    with pytest.raises(ValueError, match="trunk checkpoint was made with"):
        run_ranks(1, _job, 29, ckpt, None, tmp_path / "out.pt", 2)


def test_pocket_sampling_refused_before_trunk():
    batch = {"pocket_sampling_enabled": torch.tensor([True])}  # no trunk inputs
    with pytest.raises(NotImplementedError, match="pocket sampling"):
        predict(
            SingleComm(),
            None,
            batch,
            num_cycles=1,
            noise_schedule=None,
            n_samples=1,
            chunk=8,
            tile_rows=8,
            device="cpu",
        )
