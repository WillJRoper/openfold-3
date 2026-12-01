# Tiled multi-GPU inference

`python -m openfold3.tiled.run` runs OpenFold3 inference with the pair
representation split across GPUs, on one or more nodes, for inputs too large
for one GPU (about 4,000 tokens and up). It takes the same weights, query
JSON and runner YAML as `run_openfold predict` and writes the same outputs.

## Installing

The tiled code is part of this package, so installing it as usual includes
it:

```bash
pip install git+https://github.com/WillJRoper/openfold-3@tiled-inference
setup_openfold
```

An existing install or container of the same upstream OpenFold3 version also
works: put a checkout of this branch first on `PYTHONPATH`
(`export PYTHONPATH=/path/to/openfold-3`; under Apptainer set
`APPTAINERENV_PYTHONPATH` and bind the checkout).

## Running

Launch one task per GPU. Under Slurm:

```bash
#SBATCH --nodes 2
#SBATCH --ntasks-per-node 2
#SBATCH --gres gpu:2
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MASTER_PORT=29500
srun --kill-on-bad-exit=1 python -m openfold3.tiled.run \
    --query_json query.json --runner_yaml runner.yml --output_dir out
```

`torchrun --nproc-per-node 4 -m openfold3.tiled.run ...` works too. With one
task, no process group is created.

Always pass `--kill-on-bad-exit=1` (or use torchrun's default behaviour). If
one rank fails, the others otherwise wait in a collective until the 2-hour
timeout.

### Options

The stock options are accepted with the same meaning: `--query_json`,
`--runner_yaml`, `--inference_ckpt_path`, `--inference_ckpt_name`,
`--num_diffusion_samples`, `--num_model_seeds`, `--use_msa_server`,
`--use_templates`, `--output_dir`, `--use_tf32` (on by default).

| Tiled option | Default | Meaning |
|---|---|---|
| `--attention` | `plain` | Triangle-attention kernel: `plain`, `cueq`, `triton`, `deepspeed`, `lma`. `plain` reproduces stock OpenFold3 with plain kernels; the others are faster but change results by more than stock's own run-to-run noise. |
| `--tile_rows` | 64 | Rows per tile. Smaller uses less memory per step. |
| `--chunk` | 32 | Channel chunk for triangle multiplication. |
| `--checkpoint` | off | Save the trunk and diffusion outputs so a killed job can resume. |
| `--stop_after` | none | `trunk` or `diffusion`: stop after that stage. Needs `--checkpoint`. |
| `--deterministic` | off | Deterministic kernels: with the same seed, rank count and settings, outputs are bitwise identical on the same hardware. Slower. |

### Choosing the number of GPUs

```bash
python -m openfold3.tiled.plan --tokens 12480 --gpu gh200
```

This needs no GPU. For each GPU count it prints the predicted peak memory per
GPU for each stage and the predicted time, then suggests the smallest count
that fits, with a matching `sbatch` line. It is calibrated on GH200 with plain
kernels and assumes 3 recycles (pass `--recycles N` if `runner.yml` sets
another value). It can read a few percent low, so leave headroom.

### Long runs and queue limits

With `--checkpoint`, each finished stage is saved under
`OUTPUT_DIR/.tiled_ckpt/QUERY_seed_SEED/`. A rerun with the same arguments
loads finished stages instead of recomputing them, and may use a different
number of GPUs. With `--stop_after`, one prediction can be split across jobs,
for example the trunk in one job and the rest in the next. The checkpoint is
deleted once that prediction's outputs are written.

A trunk checkpoint holds the whole pair representation in fp32, about 80 GB at
12,500 tokens, so put the output directory on scratch storage.

## Outputs

Stock's files, names and layout, with one difference: above 5,000 tokens the
full PAE/PDE/pLDDT file is written as compressed `npz` rather than JSON, and
feature and latent dumps (`write_features`, `write_latent_outputs`) are
switched off.

## Limitations

- Pocket-constrained sampling is not supported.
- Tile and chunk sizes are set by hand; the run moves the diffusion bias
  cache to host memory when the GPU is short, but plans memory no further.
