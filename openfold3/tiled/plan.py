# SPDX-License-Identifier: Apache-2.0
"""``python -m openfold3.tiled.plan``: memory and time per rank, and which P to use.

No GPU or model needed (plan §7.5). For N tokens and P ranks, each stage's
peak device memory per rank is modelled as

    peak = c_stage * N_pad² * 4 B / P   (row panels; channel-equivalents)
         + 4 * N_pad² * 4 B             (triangle-attention bias, on every rank)
         + 3 * 1024 * N * 64 * 4 B      (MSA embedding and its updates)
         + 4 GiB                        (weights, CUDA context, tiles)

and time as t_stage * (N / 4,810)³ / P, from 4,810-token runs on GH200, with
the trunk scaled by its cycle count (recycles + 1).
# ponytail: constants fitted to GH200 runs at 4,810 tokens;
# refit from the T8 ladder, and add A100 rows, as measurements land.
"""

import argparse
import math

from openfold3.tiled.layout import padded

# Channel-equivalents of N_pad² fp32 per rank at each stage's peak:
# trunk: z, zᵀ or the template accumulator, slot and its transpose (fitted 449);
# diffusion: 24 x 16 cached biases + atom pair panel (z moved to host);
# confidence: per-sample z, its transpose and the 64-channel PDE logits.
CHANNELS = {"trunk": 450, "diffusion": 400, "confidence": 330}
# Seconds at 4,810 tokens, P = 1 equivalent (2 x the P = 2 times), GH200, plain
# attention, TF32 (t8 job 34514065); the trunk entry is per cycle. Within 11% of
# the 12,480-token plain run (job 34514066).
SECONDS_4810 = {"trunk": 900, "diffusion": 166, "confidence": 324}
RECYCLES = 3  # stock's default, which the tiled CLI keeps
GPU_GIB = {"gh200": 94.5, "a100": 79.2}


def estimate(n: int, p: int, recycles: int = RECYCLES) -> dict:
    """Peak GiB per rank and seconds, per stage, for ``n`` tokens on ``p`` ranks."""
    sq = padded(n) ** 2 * 4
    fixed = 4 * sq + 3 * 1024 * n * 64 * 4 + 4 * 2**30
    scale = (n / 4810) ** 3
    return {
        k: {
            "gib": (CHANNELS[k] * sq / p + fixed) / 2**30,
            "s": SECONDS_4810[k] * scale / p * (recycles + 1 if k == "trunk" else 1),
        }
        for k in CHANNELS
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--gpu", choices=sorted(GPU_GIB), default="gh200")
    ap.add_argument("--max_p", type=int, default=12)
    ap.add_argument("--recycles", type=int, default=RECYCLES)
    a = ap.parse_args()
    cap = GPU_GIB[a.gpu]
    print(f"{a.tokens} tokens on {a.gpu} ({cap:.0f} GiB usable per GPU)")
    head = ("P", "trunk GiB", "diff GiB", "conf GiB", "fits", "hours")
    print(" ".join(f"{h:>{w}}" for h, w in zip(head, (3, 10, 9, 9, 5, 6))))
    best = None
    for p in range(1, a.max_p + 1):
        e = estimate(a.tokens, p, a.recycles)
        peak = max(v["gib"] for v in e.values())
        # Diffusion biases move to host when short of memory (diffusion.py).
        need = max(e["trunk"]["gib"], e["confidence"]["gib"])
        fits = need <= cap
        hours = sum(v["s"] for v in e.values()) / 3600
        best = best or (p if fits else None)
        print(
            f"{p:>3} {e['trunk']['gib']:>10.1f} {e['diffusion']['gib']:>9.1f} "
            f"{e['confidence']['gib']:>9.1f} {'yes' if fits else 'no':>5} {hours:>6.2f}"
            + ("  (diffusion bias cache on host)" if fits and peak > cap else "")
        )
    if best is None:
        print(
            f"no P up to {a.max_p} fits; host-tier pair panels are needed (plan §4.4)"
        )
        return
    nodes = math.ceil(best / 2) if a.gpu == "gh200" else math.ceil(best / 4)
    per = min(best, 2 if a.gpu == "gh200" else 4)
    print(
        f"\nsuggest P = {best} (the smallest that fits; more ranks are faster):\n"
        f"  sbatch -N {nodes} --ntasks-per-node {per} --gres gpu:{per} "
        "bmrc/openfold3/tiled_inference.sh INPUT.json OUT ALIGNMENTS"
    )


if __name__ == "__main__":
    main()
