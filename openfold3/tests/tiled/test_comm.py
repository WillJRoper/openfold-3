# SPDX-License-Identifier: Apache-2.0
"""Ring, transpose and gather match the full tensor on 1-4 CPU ranks."""

import pytest
import torch

from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tiled.comm import ring, transpose
from openfold3.tiled.layout import Partition
from openfold3.tiled.store import PairArray


def _full(n_pad, channels):
    # Asymmetric on purpose: a transpose bug cannot hide behind z == zᵀ.
    g = torch.Generator().manual_seed(0)
    return torch.randn(n_pad, n_pad, channels, generator=g, dtype=torch.float64)


def _check(comm, n, channels, device="cpu"):
    part = Partition(n, comm.size)
    full = _full(part.n_pad, channels).to(device)
    z = PairArray.from_full(full, part, comm.rank)

    owners = []
    for owner, block in ring(comm, part, z.local):
        torch.testing.assert_close(block, full[part.rows(owner)], rtol=0, atol=0)
        owners.append(owner)
    assert sorted(owners) == list(range(comm.size))

    zt = transpose(comm, part, z.local)
    torch.testing.assert_close(
        zt, full.transpose(0, 1)[part.rows(comm.rank)], rtol=0, atol=0
    )
    torch.testing.assert_close(transpose(comm, part, zt), z.local, rtol=0, atol=0)

    torch.testing.assert_close(z.gather_full(comm), full, rtol=0, atol=0)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "n", [17, 37, 64]
)  # pad to 32, 48, 64: uneven panels at 3 ranks for 17 and 64
def test_ring_transpose_gather(world, n):
    run_ranks(world, _check, n, 5)
