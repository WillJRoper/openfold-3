# SPDX-License-Identifier: Apache-2.0
"""Tiled Pairformer block and stack match stock OpenFold3 (plan T4).

Random weights, fp64 on CPU, 1-4 ranks, masked padding. The reference is the
stock module's inference path (``inplace_safe=True``, chunked) and its
training-style path; both must agree with the tiled run.
"""

import pytest
import torch

from openfold3.core.model.latent.pairformer import PairFormerStack
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tiled.layout import Partition
from openfold3.tiled.ops.pairformer import pairformer_stack
from openfold3.tiled.store import PairArray

C_S, C_Z = 24, 16


def _stack(blocks):
    torch.manual_seed(0)
    stack = PairFormerStack(
        c_s=C_S,
        c_z=C_Z,
        c_hidden_pair_bias=6,
        no_heads_pair_bias=4,
        c_hidden_mul=12,
        c_hidden_pair_att=8,
        no_heads_pair=4,
        no_blocks=blocks,
        transition_type="swiglu",
        transition_n=2,
        pair_dropout=0.25,
        fuse_projection_weights=False,
        blocks_per_ckpt=None,
        inf=1e9,
    )
    for p in stack.parameters():  # zero inits would hide whole sub-layers
        p.data.normal_(std=0.3)
    return stack.double().eval()


def _inputs(n):
    n_pad = Partition(n, 1).n_pad
    g = torch.Generator().manual_seed(1)
    z = torch.randn(n_pad, n_pad, C_Z, generator=g, dtype=torch.float64)
    s = torch.randn(n_pad, C_S, generator=g, dtype=torch.float64)
    valid = torch.zeros(n_pad, dtype=torch.float64)
    valid[:n] = 1
    return s, z, valid, valid[:, None] * valid[None, :]


def _stock(stack, s, z, valid, mask, inplace):
    with torch.no_grad():
        so, zo = stack(
            s[None].clone(),
            z[None].clone(),
            single_mask=valid[None],
            pair_mask=mask[None],
            chunk_size=8 if inplace else None,
            inplace_safe=inplace,
        )
    return so[0], zo[0]


def _run(comm, n, blocks, chunk, tile_rows):
    stack = _stack(blocks)
    s, z, valid, mask = _inputs(n)
    s_want, z_want = _stock(stack, s, z, valid, mask, inplace=True)
    s_train, z_train = _stock(stack, s, z, valid, mask, inplace=False)
    torch.testing.assert_close(z_train, z_want, rtol=1e-9, atol=1e-9)
    part = Partition(n, comm.size)
    zp = PairArray.from_full(z, part, comm.rank)
    mp = PairArray.from_full(mask, part, comm.rank)
    with torch.no_grad():
        s_got = pairformer_stack(
            comm,
            stack,
            s,
            zp,
            valid,
            mp,
            chunk=chunk,
            tile_rows=tile_rows,
            device="cpu",
        )
    z_got = zp.gather_full(comm)
    # Valid region only: padded rows of s and z are masked downstream, and the
    # stock path leaves them in an implementation-defined state.
    v = slice(0, n)
    for got, want in ((z_got[v, v], z_want[v, v]), (s_got[v], s_want[v])):
        torch.testing.assert_close(
            got, want, rtol=1e-9, atol=1e-9 * want.abs().max().item()
        )
    # s must be identical on every rank (plan §4.1).
    for other in comm.all_gather(s_got.contiguous()):
        torch.testing.assert_close(other, s_got, rtol=0, atol=0)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize("n, blocks, chunk, tile_rows", [(37, 1, 1, 1), (61, 3, 5, 7)])
def test_stack_matches_stock(world, n, blocks, chunk, tile_rows):
    run_ranks(world, _run, n, blocks, chunk, tile_rows)
