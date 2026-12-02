# SPDX-License-Identifier: Apache-2.0
import pytest

from openfold3.tiled.layout import Partition, padded

CASES = [
    (n, w) for n in (1, 15, 17, 37, 129) for w in (1, 2, 3, 4, 5) if padded(n) >= w
]


@pytest.mark.parametrize("n, world", CASES)
def test_panels_cover_rows_once(n, world):
    part = Partition(n, world)
    covered = [
        i for r in range(world) for i in range(*part.rows(r).indices(part.n_pad))
    ]
    assert covered == list(range(part.n_pad))
    sizes = [part.panel_rows(r) for r in range(world)]
    assert max(sizes) - min(sizes) <= 1
    assert all(
        part.owner(i) == r
        for r in range(world)
        for i in range(*part.rows(r).indices(part.n_pad))
    )


@pytest.mark.parametrize("n, world", CASES)
@pytest.mark.parametrize("tile", [(1, 16), (3, 7), (1000, 1000)])
def test_tiles_cover_panel_once(n, world, tile):
    part = Partition(n, world)
    for rank in range(world):
        seen = [
            (i, j)
            for rows, cols in part.tiles(rank, *tile)
            for i in range(rows.start, rows.stop)
            for j in range(cols.start, cols.stop)
        ]
        rows = part.rows(rank)
        assert sorted(seen) == [
            (i, j) for i in range(rows.start, rows.stop) for j in range(part.n_pad)
        ]


def test_rejects_more_ranks_than_rows():
    with pytest.raises(ValueError):
        Partition(5, 17)  # 16 padded rows
