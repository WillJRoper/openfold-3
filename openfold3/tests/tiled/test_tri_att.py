# SPDX-License-Identifier: Apache-2.0
"""Tiled triangle attention and pair-bias attention match stock OpenFold3 (T3).

fp64 on CPU, plain attention, 1-4 ranks, uneven panels, minimum tiles,
asymmetric z, masked padding. The reference is stock code as ``PairBlock`` and
``PairFormerBlock`` call it.
"""

import pytest
import torch

from openfold3.core.model.layers.attention_pair_bias import AttentionPairBias
from openfold3.core.model.layers.triangular_attention import TriangleAttention
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tiled.comm import SingleComm
from openfold3.tiled.layout import Partition
from openfold3.tiled.ops.tri_att import choose_backend, pair_bias_attention, tri_att
from openfold3.tiled.store import PairArray

C_Z, C_S, HIDDEN, HEADS = 16, 24, 8, 4


def _randomise(mod):
    torch.manual_seed(0)
    for p in mod.parameters():  # zero inits ("final", "gating") would hide bugs
        p.data.normal_(std=0.5)
    return mod.double().eval()


def _inputs(n, device="cpu", dtype=torch.float64):
    n_pad = Partition(n, 1).n_pad
    g = torch.Generator().manual_seed(1)
    z = torch.randn(n_pad, n_pad, C_Z, generator=g, dtype=torch.float64)
    z = z + 0.01 * torch.arange(n_pad, dtype=torch.float64)[:, None, None]
    valid = torch.zeros(n_pad, dtype=torch.float64)
    valid[:n] = 1
    holes = (torch.rand(n_pad, n_pad, generator=g) > 0.1).double()
    mask = valid[:, None] * valid[None, :] * holes
    s = torch.randn(n_pad, C_S, generator=g, dtype=torch.float64)
    return [t.to(device, dtype) for t in (z, mask, s, valid)]


def _stock_tri_att(mod, z, mask, starting, flags=None):
    flags = flags or {}
    with torch.no_grad():
        if starting:
            return z + mod(z, mask=mask, **flags)
        zt = z.transpose(0, 1)
        return (
            zt + mod(zt, mask=mask.transpose(0, 1), transpose_bias=True, **flags)
        ).transpose(0, 1)


def _run_tri_att(
    comm,
    n,
    starting,
    tile_rows,
    device="cpu",
    dtype=torch.float64,
    tol=1e-10,
    backend=None,
):
    mod = _randomise(TriangleAttention(C_Z, HIDDEN, HEADS, inf=1e9)).to(device, dtype)
    z, mask, _, _ = _inputs(n, device, dtype)
    flags = {} if backend is None else backend
    want = _stock_tri_att(mod, z, mask, starting, flags) - z
    part = Partition(n, comm.size)
    zp, mp = (
        PairArray.from_full(z, part, comm.rank),
        PairArray.from_full(mask, part, comm.rank),
    )
    with torch.no_grad():
        tri_att(
            comm,
            mod,
            zp,
            mp,
            starting=starting,
            tile_rows=tile_rows,
            device=device,
            flags=flags,
        )
    got = zp.gather_full(comm) - z
    scale = want.abs().max().item()
    torch.testing.assert_close(got, want, rtol=tol, atol=tol * scale)
    return (got - want).abs().max().item() / scale


def _check_tri_att(comm, *args):
    _run_tri_att(comm, *args)


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize("n, tile_rows", [(37, 1), (64, 3), (129, 1000)])
def test_tri_att_matches_stock(starting, world, n, tile_rows):
    run_ranks(world, _check_tri_att, n, starting, tile_rows)


@pytest.mark.parametrize("starting", [True, False])
def test_tri_att_plain_score_budget(monkeypatch, starting):
    """A score budget of 2 rows per call still matches stock exactly."""
    import openfold3.tiled.ops.tri_att as ta

    n_pad = Partition(37, 1).n_pad
    monkeypatch.setattr(ta, "PLAIN_SCORE_BYTES", 2 * HEADS * n_pad**2 * 8)
    _run_tri_att(SingleComm(), 37, starting, 1000)


def _apb():
    return _randomise(
        AttentionPairBias(
            c_q=C_S,
            c_k=C_S,
            c_v=C_S,
            c_s=C_S,
            c_z=C_Z,
            c_hidden=6,
            no_heads=HEADS,
            gating=True,
            inf=1e9,
        )
    )


def _run_apb(comm, n, tile_rows):
    mod = _apb()
    z, _, s, valid = _inputs(n)
    with torch.no_grad():
        want = mod(
            a=s[None], z=z[None], mask=valid[None], use_high_precision_attention=True
        )[0]
        part = Partition(n, comm.size)
        got = pair_bias_attention(
            comm,
            mod,
            s,
            PairArray.from_full(z, part, comm.rank),
            valid,
            tile_rows=tile_rows,
            device="cpu",
        )
    # Padding query rows attend over valid keys only, like stock; compare all rows.
    torch.testing.assert_close(
        got, want, rtol=1e-10, atol=1e-10 * want.abs().max().item()
    )


@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize("n, tile_rows", [(37, 1), (129, 7)])
def test_pair_bias_attention_matches_stock(world, n, tile_rows):
    run_ranks(world, _run_apb, n, tile_rows)


@pytest.mark.parametrize("starting", [True, False])
def test_padding_does_not_change_valid_region(starting):
    n = 37
    mod = _randomise(TriangleAttention(C_Z, HIDDEN, HEADS, inf=1e9))
    z, mask, _, _ = _inputs(n)
    part = Partition(n, 1)
    zp = PairArray.from_full(z, part, 0)
    with torch.no_grad():
        tri_att(
            SingleComm(),
            mod,
            zp,
            PairArray.from_full(mask, part, 0),
            starting=starting,
            tile_rows=5,
            device="cpu",
        )
    want = _stock_tri_att(mod, z[:n, :n], mask[:n, :n], starting)
    torch.testing.assert_close(zp.local[:n, :n], want, rtol=1e-10, atol=1e-10)


def test_choose_backend_on_cpu_returns_a_working_path():
    mod = _randomise(TriangleAttention(C_Z, HIDDEN, HEADS, inf=1e9)).float()
    name, flags, timings = choose_backend(mod, torch.randn(4, 48, C_Z), "cpu")
    assert name in ("plain", "lma") and "plain" in timings
