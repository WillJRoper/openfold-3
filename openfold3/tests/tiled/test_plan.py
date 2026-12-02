# SPDX-License-Identifier: Apache-2.0
"""GPU-count planner: memory model and the P it suggests."""

import sys

from openfold3.tiled import plan


def test_memory_falls_with_ranks():
    a, b = plan.estimate(12480, 2), plan.estimate(12480, 4)
    assert all(b[k] < a[k] for k in plan.CHANNELS)


def _run(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["plan", *args])
    plan.main()
    return capsys.readouterr().out


def test_suggests_smallest_fitting_p(monkeypatch, capsys):
    # Measured: 12,480 tokens peaks at about 87 GiB per GPU on 4 GPUs.
    out = _run(
        monkeypatch,
        capsys,
        "--tokens",
        "12480",
        "--gpu_mem",
        "94.5",
        "--gpus_per_node",
        "2",
        "--max_p",
        "8",
    )
    assert "smallest P that fits: 4 GPUs" in out
    assert "2 node(s) x 2 GPUs each" in out


def test_nothing_fits(monkeypatch, capsys):
    out = _run(
        monkeypatch, capsys, "--tokens", "12480", "--gpu_mem", "10", "--max_p", "2"
    )
    assert "no P up to 2 fits" in out
