# SPDX-License-Identifier: Apache-2.0
"""How the rows of an N x N pair tensor are divided among ranks.

v1 uses 1D row panels: each rank owns a contiguous block of rows and every
column. A 2D grid (plan T10) would add a column split here; callers only ask
a ``Partition`` which rows a rank owns and which tiles to visit.
"""

from collections.abc import Iterator
from dataclasses import dataclass

# N is padded to a multiple of this so fused attention kernels get an aligned
# last dimension without making a padded copy (plan §4.1).
ALIGN = 16


def padded(n: int, align: int = ALIGN) -> int:
    """Rounds ``n`` up to a multiple of ``align``.

    Args:
        n: Token count.
        align: Alignment.

    Returns:
        The padded count.
    """
    return -(-n // align) * align


@dataclass(frozen=True)
class Partition:
    """Contiguous, near-equal row panels of a padded N x N pair tensor.

    Panels differ by at most one row; the first ``n_pad % world`` ranks take
    the extra row. Padding rows and columns (index >= ``n``) are masked out by
    the model, never by the partition.

    Attributes:
        n: True token count.
        world: Number of ranks.
        align: Padding alignment for N.
    """

    n: int
    world: int
    align: int = ALIGN

    def __post_init__(self):
        if self.world < 1 or self.n < 1:
            raise ValueError(f"need n >= 1 and world >= 1, got {self.n}, {self.world}")
        if self.n_pad < self.world:
            raise ValueError(f"{self.world} ranks for only {self.n_pad} padded rows")

    @property
    def n_pad(self) -> int:
        """Padded token count; the size of both pair dimensions."""
        return padded(self.n, self.align)

    def rows(self, rank: int) -> slice:
        """Global rows owned by ``rank``.

        Args:
            rank: Rank index.

        Returns:
            The rank's half-open row range.
        """
        base, extra = divmod(self.n_pad, self.world)
        start = rank * base + min(rank, extra)
        return slice(start, start + base + (rank < extra))

    def panel_rows(self, rank: int) -> int:
        """Number of rows owned by ``rank``."""
        r = self.rows(rank)
        return r.stop - r.start

    def owner(self, row: int) -> int:
        """Rank that owns global ``row``."""
        base, extra = divmod(self.n_pad, self.world)
        cut = extra * (base + 1)  # rows below this belong to the longer panels
        return row // (base + 1) if row < cut else extra + (row - cut) // base

    def tiles(
        self, rank: int, tile_rows: int, tile_cols: int
    ) -> Iterator[tuple[slice, slice]]:
        """Tiles covering ``rank``'s panel, in row-major order.

        Args:
            rank: Rank whose panel to cover.
            tile_rows: Rows per tile (the last tile in each column may be shorter).
            tile_cols: Columns per tile (likewise).

        Yields:
            (rows, cols): Global row and column slices of one tile.
        """
        r = self.rows(rank)
        for i in range(r.start, r.stop, tile_rows):
            for j in range(0, self.n_pad, tile_cols):
                yield (
                    slice(i, min(i + tile_rows, r.stop)),
                    slice(j, min(j + tile_cols, self.n_pad)),
                )
