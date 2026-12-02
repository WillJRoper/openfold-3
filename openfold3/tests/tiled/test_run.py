# SPDX-License-Identifier: Apache-2.0
"""CLI pieces that need no model: argument checks, runner config, output settings."""

import argparse
import sys

import pytest

from openfold3.tiled import run


@pytest.mark.parametrize(
    "v, want",
    [
        ("true", True),
        ("Yes", True),
        ("1", True),
        ("false", False),
        ("off", False),
        ("0", False),
    ],
)
def test_bool(v, want):
    assert run._bool(v) is want


def test_bool_rejects_other():
    with pytest.raises(argparse.ArgumentTypeError):
        run._bool("maybe")


def test_stop_after_needs_checkpoint(monkeypatch):
    argv = ["run", "--query_json", "q.json", "--stop_after", "trunk"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="needs --checkpoint"):
        run.main()


@pytest.mark.parametrize("yml, want", [(None, 3), ("num_recycles: 7", 7)])
def test_recycles_stock_unless_set(tmp_path, monkeypatch, yml, want):
    monkeypatch.setenv("OPENFOLD_CACHE", str(tmp_path))  # no user default runner.yml
    (tmp_path / "w.pt").write_bytes(b"")  # weights are not loaded here
    runner_yaml = None
    if yml:
        runner_yaml = tmp_path / "r.yml"
        runner_yaml.write_text(
            "model_update:\n  custom:\n    architecture:\n      shared:\n"
            f"        {yml}\n"
        )
    a = argparse.Namespace(
        runner_yaml=runner_yaml,
        inference_ckpt_path=tmp_path / "w.pt",
        inference_ckpt_name=None,
        num_diffusion_samples=None,
        num_model_seeds=None,
        use_msa_server=False,
        use_templates=False,
        output_dir=tmp_path / "out",
    )
    assert run._runner(a).model_config.architecture.shared.num_recycles == want


def test_writer_settings_by_size():
    stock = {
        "full_confidence_output_format": "json",
        "write_features": True,
        "write_latent_outputs": True,
    }
    assert run._writer_settings(dict(stock), run.NPZ_TOKEN_CUTOFF) == stock
    big = run._writer_settings(dict(stock), run.NPZ_TOKEN_CUTOFF + 1)
    assert big == {
        "full_confidence_output_format": "npz",
        "write_features": False,
        "write_latent_outputs": False,
    }


def test_run_openfold_forwards_to_tiled_commands():
    from click.testing import CliRunner

    from openfold3.run_openfold import cli

    r = CliRunner().invoke(
        cli, ["predict-tiled", "--query_json", "q.json", "--stop_after", "trunk"]
    )
    assert "needs --checkpoint" in str(r.exception)
    r = CliRunner().invoke(cli, ["plan-tiled", "--tokens", "1000", "--gpu_mem", "80"])
    assert r.exit_code == 0 and "smallest P that fits: 1" in r.output
