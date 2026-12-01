# SPDX-License-Identifier: Apache-2.0
"""Tiled triangle multiplication matches stock OpenFold3 (plan T2).

fp64 on CPU, 1-4 ranks, uneven panels, minimum tiles and channel chunks,
masked padding, against both stock code paths: the training path and the
in-place chunked inference path (``_inplace_chunk_size=256``) that
``predict`` uses.
"""

import pytest
import torch

from openfold3.core.model.layers.triangular_multiplicative_update import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tiled.layout import Partition
from openfold3.tiled.ops.tri_mul import tri_mul
from openfold3.tiled.store import PairArray

C_Z, HIDDEN = 16, 12


def _setup(n, outgoing):
    torch.manual_seed(0)
    cls = TriangleMultiplicationOutgoing if outgoing else TriangleMultiplicationIncoming
    mod = cls(C_Z, HIDDEN).double().eval()
    for p in mod.parameters():  # "final"/"gating" inits are zeros; randomise
        p.data.normal_(std=0.5)
    n_pad = Partition(n, 1).n_pad
    g = torch.Generator().manual_seed(1)
    z = torch.randn(n_pad, n_pad, C_Z, generator=g, dtype=torch.float64)
    z = z + 0.01 * torch.arange(n_pad, dtype=torch.float64)[:, None, None]  # asymmetric
    valid = torch.zeros(n_pad, dtype=torch.float64)
    valid[:n] = 1
    holes = (torch.rand(n_pad, n_pad, generator=g) > 0.1).double()
    mask = valid[:, None] * valid[None, :] * holes
    return mod, z, mask


def _reference(mod, z, mask):
    with torch.no_grad():
        train = z + mod(z, mask=mask, inplace_safe=False)
        infer = mod(z.clone(), mask=mask, inplace_safe=True, _add_with_inplace=True)
    return train, infer


def _run(
    comm, n, outgoing, chunk, tile_rows, device="cpu", dtype=torch.float64, tol=1e-10
):
    mod, z, mask = _setup(n, outgoing)
    mod, z, mask = mod.to(device, dtype), z.to(device, dtype), mask.to(device, dtype)
    train, infer = _reference(mod, z, mask)
    torch.testing.assert_close(train, infer, rtol=tol, atol=tol)  # stock paths agree
    part = Partition(n, comm.size)
    zp = PairArray.from_full(z, part, comm.rank)
    mp = PairArray.from_full(mask, part, comm.rank)
    with torch.no_grad():
        tri_mul(comm, mod, zp, mp, chunk=chunk, tile_rows=tile_rows, device=device)
    # Compare updates, not z + update: a large z would hide errors in the sum.
    got, want = zp.gather_full(comm) - z, train - z
    scale = want.abs().max().item()
    torch.testing.assert_close(got, want, rtol=tol, atol=tol * scale)
    return (got - want).abs().max().item() / scale


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "n, chunk, tile_rows",
    [(37, 1, 1), (64, 5, 3), (129, 12, 1000)],  # min chunk/tile, uneven, whole
)
def test_matches_stock(outgoing, world, n, chunk, tile_rows):
    run_ranks(world, _check, n, outgoing, chunk, tile_rows)


def _check(comm, *args):
    _run(comm, *args)  # run_ranks discards return values


@pytest.mark.parametrize("outgoing", [True, False])
def test_padding_does_not_change_valid_region(outgoing):
    # The model runs at n_pad with padding masked; the valid region must equal
    # stock OF3 run at the true size.
    n = 37
    mod, z, mask = _setup(n, outgoing)
    part = Partition(n, 1)
    zp = PairArray.from_full(z, part, 0)
    from openfold3.tiled.comm import SingleComm

    with torch.no_grad():
        tri_mul(
            SingleComm(),
            mod,
            zp,
            PairArray.from_full(mask, part, 0),
            chunk=4,
            tile_rows=8,
            device="cpu",
        )
        want = z[:n, :n] + mod(z[:n, :n], mask=mask[:n, :n], inplace_safe=False)
    torch.testing.assert_close(zp.local[:n, :n], want, rtol=1e-10, atol=1e-10)
