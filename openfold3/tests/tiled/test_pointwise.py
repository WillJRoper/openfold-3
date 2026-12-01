# SPDX-License-Identifier: Apache-2.0
"""Stock OpenFold3 pointwise modules applied tile by tile match the full tensor.

No communication is involved, so every rank's panel is checked in one process.
"""

import pytest
import torch

from openfold3.core.model.layers.transition import SwiGLUTransition
from openfold3.core.model.primitives import LayerNorm, Linear
from openfold3.tiled.layout import Partition
from openfold3.tiled.ops.pointwise import map_tiles
from openfold3.tiled.store import PairArray

C = 16


def _modules():
    torch.manual_seed(0)
    ln, lin, trans = LayerNorm(C), Linear(C, 8, init="default"), SwiGLUTransition(C, 2)
    for m in (ln, lin, trans):
        for p in m.parameters():  # random, so a dropped bias or scale is caught
            p.data.normal_()
    return [m.double() for m in (ln, lin, trans)]


@pytest.mark.parametrize("n, world", [(37, 1), (37, 3), (64, 4), (129, 5)])
@pytest.mark.parametrize("tile", [(1, 16), (3, 32), (1000, 1000)])
def test_matches_full_tensor(n, world, tile):
    ln, lin, trans = _modules()
    part = Partition(n, world)
    g = torch.Generator().manual_seed(1)
    full = torch.randn(part.n_pad, part.n_pad, C, generator=g, dtype=torch.float64)
    mask = (torch.rand(part.n_pad, part.n_pad, generator=g) > 0.2).double()
    cases = [
        (lambda x: ln(x), ln(full), C),
        (lambda x: lin(x), lin(full), 8),
        (lambda x, m: trans(x, mask=m), trans(full, mask=mask), C),
    ]
    for fn, want, c_out in cases:
        for rank in range(world):
            src = PairArray.from_full(full, part, rank)
            out = PairArray.empty(part, rank, (c_out,), torch.float64)
            extra = (
                [PairArray.from_full(mask, part, rank)]
                if fn.__code__.co_argcount == 2
                else []
            )
            map_tiles(fn, src, out, tile, "cpu", *extra)
            torch.testing.assert_close(
                out.local, want[part.rows(rank)], rtol=1e-12, atol=1e-12
            )


def test_in_place():
    (ln, _, _) = _modules()
    part = Partition(37, 2)
    full = torch.randn(part.n_pad, part.n_pad, C, dtype=torch.float64)
    z = PairArray.from_full(full, part, 1)
    map_tiles(lambda x: x + ln(x), z, z, (2, 16), "cpu")
    torch.testing.assert_close(
        z.local, (full + ln(full))[part.rows(1)], rtol=1e-12, atol=1e-12
    )
