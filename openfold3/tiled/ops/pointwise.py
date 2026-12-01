# SPDX-License-Identifier: Apache-2.0
"""Operations that act on each pair position (i, j) independently.

LayerNorm, Linear, SwiGLU transitions, gating and masking need no
communication: the stock OpenFold3 module runs on each tile of this rank's
panel (plan §4.3). The maths is the stock module's own; only the GEMM shapes
differ, so results agree to rounding, not bitwise.
"""

from collections.abc import Callable

import torch

from openfold3.tiled.store import PairArray, stream_tiles


def map_tiles(
    fn: Callable[..., torch.Tensor],
    src: PairArray,
    out: PairArray,
    tile: tuple[int, int],
    device: torch.device | str,
    *extra: PairArray,
) -> None:
    """Writes ``fn(src_tile, *extra_tiles)`` into ``out`` tile by tile.

    ``out`` may be ``src`` (in place), since each tile is read before its own
    write and no other tile depends on it.

    Args:
        fn: Maps ``[rows, cols, C_in]`` (plus matching extra tiles, e.g. a
            ``[rows, cols]`` pair mask) to ``[rows, cols, C_out]``.
        src: Input panel.
        out: Output panel on the same partition and rank.
        tile: (rows, cols) per tile, e.g. from ``planner.pointwise_tile``.
        device: Compute device; tiles on other tiers are streamed to it.
        *extra: Further input panels, tiled the same way.
    """
    tiles = list(src.part.tiles(src.rank, *tile))
    others = [stream_tiles(e, tiles, device) for e in extra]
    for rows, cols, x in stream_tiles(src, tiles, device):
        args = [next(o)[2] for o in others]
        y = fn(x, *args)
        out.tile(rows, cols).copy_(y, non_blocking=True)
    if torch.device(device).type == "cuda":
        torch.cuda.current_stream(device).synchronize()  # outputs may be on host
