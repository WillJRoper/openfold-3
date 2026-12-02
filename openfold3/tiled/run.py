# SPDX-License-Identifier: Apache-2.0
"""``run_openfold predict-tiled``: stock ``run_openfold predict``, tiled.

Launch one process per GPU (``srun`` or ``torchrun``); any number of ranks,
on any number of nodes. Inputs, runner YAML and outputs are stock's.

Rank 0 runs the stock front end (query set, completed-query skipping, MSA and
template preprocessing, featurisation) and writes stock-format outputs; every
rank loads the weights and shares the tiled work. The process group starts
only after the front end is set up, because the stock data module changes
behaviour under a world size above 1.
"""

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path

import torch

from openfold3.core.config import config_utils
from openfold3.core.model.structure.diffusion_module import create_noise_schedule
from openfold3.entry_points.import_utils import _configure_torch_backend, _enable_tf32
from openfold3.entry_points.parameters import DEFAULT_CACHE_PATH
from openfold3.tiled.comm import SingleComm, TorchComm, broadcast_object
from openfold3.tiled.model import share_batch
from openfold3.tiled.ops.tri_att import BACKENDS
from openfold3.tiled.predict import predict

logger = logging.getLogger(__name__)
# Above this many tokens, full PAE/PDE go to npz (stock JSON builds GB strings).
NPZ_TOKEN_CUTOFF = 5000


def _bool(v: str) -> bool:
    """Stock's click ``type=bool`` spellings: true/false, yes/no, 1/0."""
    if v.lower() in ("1", "true", "t", "yes", "y", "on"):
        return True
    if v.lower() in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"not a boolean: {v}")


def _args(argv=None):
    p = argparse.ArgumentParser(
        prog="run_openfold predict-tiled", description=__doc__.split("\n\n")[0]
    )
    p.add_argument("--query_json", type=Path, required=True)
    p.add_argument("--runner_yaml", type=Path)
    p.add_argument("--inference_ckpt_path", type=Path)
    p.add_argument("--inference_ckpt_name")
    p.add_argument("--num_diffusion_samples", type=int)
    p.add_argument("--num_model_seeds", type=int)
    p.add_argument("--use_msa_server", type=_bool)
    p.add_argument("--use_templates", type=_bool)
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--use_tf32", type=_bool, default=True)
    p.add_argument(
        "--attention",
        choices=sorted(BACKENDS),
        default="plain",
        # Plain matches stock OF3's plain kernels; cuEq shifts stock's own
        # outputs at about 2k tokens.
        help="triangle attention kernel (fused kernels need whole rows)",
    )
    p.add_argument("--tile_rows", type=int, default=64, help="rows per tile")
    p.add_argument(
        "--chunk", type=int, default=32, help="triangle multiplication channel chunk"
    )
    p.add_argument(
        "--checkpoint",
        action="store_true",
        help="save stage checkpoints (trunk, diffusion) to resume from",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="use deterministic kernels where PyTorch has them, warning where "
        "it has none (slower)",
    )
    p.add_argument(
        "--stop_after",
        choices=["trunk", "diffusion"],
        help="stop after this stage (needs --checkpoint)",
    )
    return p.parse_args(argv)


def _runner(a):
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.entry_points.validator import InferenceExperimentConfig

    default_yml = (
        Path(os.environ.get("OPENFOLD_CACHE") or DEFAULT_CACHE_PATH) / "runner.yml"
    )
    runner_args = {}
    user_default = None
    if default_yml.exists():
        config_utils.deep_update(runner_args, config_utils.load_yaml(default_yml))
        user_default = default_yml.resolve()
    if a.runner_yaml:
        config_utils.deep_update(runner_args, config_utils.load_yaml(a.runner_yaml))
    cfg = InferenceExperimentConfig(
        inference_ckpt_path=a.inference_ckpt_path,
        inference_ckpt_name=a.inference_ckpt_name,
        user_default_runner_yaml_path=user_default,
        **runner_args,
    )
    return InferenceExperimentRunner(
        cfg,
        a.num_diffusion_samples,
        a.num_model_seeds,
        a.use_msa_server,
        a.use_templates,
        a.output_dir,
    )


def main(argv=None):
    a = _args(argv)
    if a.stop_after and not a.checkpoint:
        raise SystemExit("--stop_after needs --checkpoint")
    logging.basicConfig(level=logging.INFO)
    _configure_torch_backend()
    if a.use_tf32:
        _enable_tf32()
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    env = os.environ
    world = int(env.get("WORLD_SIZE", env.get("SLURM_NTASKS", 1)))
    rank = int(env.get("RANK", env.get("SLURM_PROCID", 0)))
    if torch.cuda.is_available():
        torch.cuda.set_device(int(env.get("LOCAL_RANK", env.get("SLURM_LOCALID", 0))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        InferenceQuerySet,
    )

    runner = _runner(a)
    loader = None
    if rank == 0:  # stock front end, before any process group exists
        queries = InferenceQuerySet.from_json(a.query_json)
        if runner.experiment_config.experiment_settings.skip_existing:
            queries = runner.remove_completed_queries_from_query_set(queries)
        runner.inference_query_set = queries
        if queries.queries:
            dm = runner.lightning_data_module
            dm.prepare_data()
            dm.setup("predict")
            # As stock's LogInferenceQuerySet callback.
            runner.output_dir.mkdir(parents=True, exist_ok=True)
            (runner.output_dir / "inference_query_set.json").write_text(
                dm.inference_config.query_set.model_dump_json(indent=4)
            )
            loader = dm.predict_dataloader()
    runner.setup()  # weights, on every rank
    lm = runner.lightning_module
    model = lm.model.to(device).eval()
    comm = TorchComm.init() if world > 1 else SingleComm()

    cfg = model.config
    sched = create_noise_schedule(
        no_rollout_steps=model.shared.diffusion.no_full_rollout_steps,
        **cfg.architecture.noise_schedule,
        dtype=torch.float32,
        device=device,
    )
    kw = {
        "num_cycles": model.shared.num_recycles + 1,
        "noise_schedule": sched,
        "n_samples": model.shared.diffusion.no_full_rollout_samples,
        "chunk": a.chunk,
        "tile_rows": a.tile_rows,
        "device": device,
        "flags": BACKENDS[a.attention],
        "stop_after": a.stop_after,
    }
    done = stopped = 0
    items = iter(loader) if loader is not None else iter(())
    try:
        while True:
            batch = None
            if rank == 0:
                batch = next(items, None)
                while batch is not None and (
                    not batch.get("valid_sample") or batch.get("repeated_sample")
                ):
                    batch = next(items, None)
            if not broadcast_object(comm, {"go": batch is not None})["go"]:
                break
            # Unlike stock, an exception ends the run rather than skipping
            # the query: every rank would have to agree to skip it.
            written = _one(comm, runner, lm, model, batch, kw, a)
            done, stopped = done + written, stopped + (not written)
    finally:
        if rank == 0:
            runner.cleanup()
    if rank == 0:
        logger.info("tiled predict: %d written, %d stopped early", done, stopped)
    if world > 1:
        torch.distributed.destroy_process_group()


def _one(comm, runner, lm, model, batch, kw, a) -> bool:
    """Predicts and writes one (query, seed). False if ``--stop_after`` ended it."""
    from openfold3.core.runners.writer import OF3OutputWriter

    rank = comm.rank
    t0 = time.perf_counter()
    meta = None
    if rank == 0:
        seed = batch["seed"].cpu().tolist()
        batch["seed"] = seed
        lm.reseed(seed[0])  # as stock predict_step
        dev = kw["device"]
        batch = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
        meta = {"query_id": batch["query_id"][0], "seed": seed[0]}
    meta = broadcast_object(comm, meta)
    mine = share_batch(comm, batch)
    n = mine["token_mask"].shape[-1]
    ckpt = None
    if a.checkpoint:
        ckpt = (
            runner.output_dir
            / ".tiled_ckpt"
            / f"{meta['query_id']}_seed_{meta['seed']}"
        )
    if rank == 0:
        logger.info(
            "tiled predict %s seed %s: %d tokens on %d ranks",
            meta["query_id"],
            meta["seed"],
            n,
            comm.size,
        )
    out = predict(comm, model, mine, ckpt=ckpt, **kw)
    if out is None or rank != 0:
        return out is not None
    settings = _writer_settings(runner.output_writer_settings.model_dump(), n)
    writer = OF3OutputWriter(output_dir=runner.output_dir, **settings)
    outputs = {"atom_positions_predicted": out["positions"].cpu()}
    batch = {k: v.unsqueeze(1) if torch.is_tensor(v) else v for k, v in batch.items()}
    writer.write_all_outputs(batch, outputs, out["confidence_scores"])
    # As stock's PredictTimer callback.
    sub = runner.output_dir / meta["query_id"] / f"seed_{meta['seed']}"
    runtime = {"runtime_s": time.perf_counter() - t0}
    (sub / "timing.json").write_text(json.dumps(runtime, indent=4))
    if ckpt is not None:
        shutil.rmtree(ckpt, ignore_errors=True)
    return True


def _writer_settings(settings: dict, n: int) -> dict:
    """Stock writer settings, with N² outputs made safe above NPZ_TOKEN_CUTOFF."""
    if n > NPZ_TOKEN_CUTOFF:
        if settings.get("full_confidence_output_format") == "json":
            logger.warning("%d tokens: writing full PAE/PDE as npz, not json", n)
            settings["full_confidence_output_format"] = "npz"
        for k in ("write_features", "write_latent_outputs"):
            if settings.get(k):
                logger.warning("%d tokens: %s refused (N² tensors)", n, k)
                settings[k] = False
    return settings


if __name__ == "__main__":  # template preprocessing uses a forkserver pool
    main()
