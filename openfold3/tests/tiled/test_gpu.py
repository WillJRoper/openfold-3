# SPDX-License-Identifier: Apache-2.0
"""GPU paths: host-tier panels streamed to the device, fp32 parity."""

import pytest
import torch

from openfold3.core.model.layers.transition import SwiGLUTransition
from openfold3.tiled.layout import Partition
from openfold3.tiled.ops.pointwise import map_tiles
from openfold3.tiled.store import PairArray, stream_tiles

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


@pytest.mark.parametrize("tier", ["cuda", "cpu"])  # cpu = pinned host, streamed
def test_transition_on_gpu(tier):
    torch.manual_seed(0)
    trans = SwiGLUTransition(128, 4).cuda()
    part = Partition(1000, 3)
    full = torch.randn(part.n_pad, part.n_pad, 128, device="cuda")
    mask = (torch.rand(part.n_pad, part.n_pad, device="cuda") > 0.2).float()
    with torch.no_grad():
        want = trans(full, mask=mask)
        for rank in range(part.world):
            src = PairArray.empty(part, rank, (128,), device=tier, pin=True)
            src.local.copy_(full[part.rows(rank)])
            m = PairArray.empty(part, rank, device=tier, pin=True)
            m.local.copy_(mask[part.rows(rank)])
            out = PairArray.empty(part, rank, (128,), device=tier, pin=True)
            map_tiles(lambda x, k: trans(x, mask=k), src, out, (7, 512), "cuda", m)
            torch.testing.assert_close(
                out.local.cuda(), want[part.rows(rank)], rtol=1e-6, atol=1e-5
            )


def test_device_tiles_are_views():
    part = Partition(100, 1)
    a = PairArray.empty(part, 0, (4,), device="cuda")
    for device in ("cuda", "cuda:0", torch.device("cuda")):  # as run.py passes it
        _, _, t = next(stream_tiles(a, part.tiles(0, 8, part.n_pad), device))
        assert t.data_ptr() == a.local.data_ptr()


@pytest.mark.parametrize("outgoing", [True, False])
def test_tri_mul_on_gpu(outgoing):
    from openfold3.tests.tiled.test_tri_mul import _run
    from openfold3.tiled.comm import SingleComm

    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _run(SingleComm(), 1000, outgoing, 32, 64, "cuda", torch.float32, 1e-4)
    finally:
        torch.set_float32_matmul_precision(prev)


@pytest.mark.parametrize("backend", ["plain", "triton", "cueq", "lma"])
@pytest.mark.parametrize("starting", [True, False])
def test_tri_att_backends_on_gpu(backend, starting):
    from openfold3.tests.tiled.test_tri_att import _run_tri_att
    from openfold3.tiled.comm import SingleComm
    from openfold3.tiled.ops.tri_att import BACKENDS

    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:  # tiled vs stock, both with the same kernel
        _run_tri_att(
            SingleComm(),
            500,
            starting,
            64,
            "cuda",
            torch.float32,
            1e-4,
            BACKENDS[backend],
        )
    finally:
        torch.set_float32_matmul_precision(prev)


def test_choose_backend_on_gpu_prefers_a_fused_kernel():
    from openfold3.core.model.layers.triangular_attention import TriangleAttention
    from openfold3.tiled.ops.tri_att import choose_backend

    mod = TriangleAttention(128, 32, 4, inf=1e9).cuda().eval()
    name, _, timings = choose_backend(mod, torch.randn(8, 2048, 128), "cuda")
    print("backend timings", {k: f"{v * 1e3:.1f} ms" for k, v in timings.items()})
    assert name in ("cueq", "triton", "deepspeed")
