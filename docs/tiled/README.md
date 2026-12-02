# Tiled multi-GPU inference

`run_openfold predict-tiled` is `run_openfold predict` with the pair
representation split across GPUs on one or more nodes, for inputs too large
for one GPU (about 4,000 tokens and up). Weights, query JSON, runner YAML and
outputs are as for `run_openfold predict`.

## Installing

```bash
pip install git+https://github.com/WillJRoper/openfold-3@tiled-inference
setup_openfold
```

Or put a checkout of this branch first on `PYTHONPATH` over an existing
install or container of the same upstream version (under Apptainer, set
`APPTAINERENV_PYTHONPATH` and bind the checkout).

## Choosing the number of GPUs

```bash
run_openfold plan-tiled --tokens 12480 --gpu_mem 80 --gpus_per_node 4
```

Runs without a GPU. For each GPU count it prints the predicted peak memory per
GPU of each stage, then the smallest count that fits in `--gpu_mem` (usable
GiB per GPU). Where the diffusion bias cache would move to host memory, it
prints the host memory needed. The model can read a few percent low, so leave
headroom. Run time is not predicted; it grows as about tokens³ / GPUs.

## Running

Launch one task per GPU. Under Slurm:

```bash
#SBATCH --nodes 2
#SBATCH --ntasks-per-node 2
#SBATCH --gres gpu:2
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MASTER_PORT=29500
srun --kill-on-bad-exit=1 run_openfold predict-tiled \
    --query_json query.json --runner_yaml runner.yml --output_dir out
```

- `torchrun --nproc-per-node 4 --no-python run_openfold predict-tiled ...`
  also works; one GPU needs no launcher.
- Each task uses GPU number `LOCAL_RANK` (or `SLURM_LOCALID`), so every task
  must see all of its node's GPUs: do not bind GPUs per task.
- Keep `--kill-on-bad-exit=1` (torchrun does this by default): otherwise, when
  one rank fails, the rest wait out a 2-hour timeout.

### Options

Stock options, same meaning: `--query_json`, `--runner_yaml`,
`--inference_ckpt_path`, `--inference_ckpt_name`, `--num_diffusion_samples`,
`--num_model_seeds`, `--use_msa_server`, `--use_templates`, `--output_dir`,
`--use_tf32` (on by default).

| Tiled option | Default | Meaning |
|---|---|---|
| `--attention` | `plain` | Triangle-attention kernel: `plain`, `cueq`, `triton`, `deepspeed`, `lma`. `plain` matches stock OpenFold3 with plain kernels; the others are faster but differ from it by more than stock's run-to-run noise. |
| `--tile_rows` | 64 | Rows per tile; fewer uses less memory but runs slower. |
| `--chunk` | 32 | Channel chunk for triangle multiplication. |
| `--checkpoint` | off | Save trunk and diffusion outputs so a killed job can resume. |
| `--stop_after` | none | `trunk` or `diffusion`: stop after that stage. Needs `--checkpoint`. |
| `--deterministic` | off | Deterministic kernels where PyTorch has them. With the same seed, rank count and hardware, runs repeat bitwise unless PyTorch warned of an op without one. Slower. |

### Long runs and queue limits

`--checkpoint` saves each finished stage to
`OUTPUT_DIR/.tiled_ckpt/QUERY_seed_SEED/`.

- A rerun with the same arguments, on any number of GPUs, resumes from it. A
  checkpoint whose token, recycle or sample count differs is refused.
- Add `--stop_after` to split one prediction across jobs, e.g. the trunk in
  one and the rest in the next.
- The checkpoint is deleted once outputs are written.
- A trunk checkpoint is the fp32 pair representation (about 80 GB at 12,500
  tokens): use scratch storage.

## Outputs

As stock, except above 5,000 tokens: the full PAE/PDE/pLDDT file is
compressed `npz` instead of JSON, and `write_features` and
`write_latent_outputs` are off.

## Limitations

- Pocket-constrained sampling is not supported; such queries are refused
  before the trunk runs.
- An error in one query ends the run; stock skips that query and continues.
- Tile and chunk sizes are set by hand. The only automatic memory decision is
  moving the diffusion bias cache to host memory when the GPU is short.
