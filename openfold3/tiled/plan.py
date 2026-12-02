# SPDX-License-Identifier: Apache-2.0
"""``run_openfold plan-tiled``: peak GPU memory per rank, and which P to use.

No GPU or model needed. For N tokens and P ranks, each stage's peak device
memory per rank is modelled as

    peak = c_stage * N_pad² * 4 B / P   (row panels; channel-equivalents)
         + 4 * N_pad² * 4 B             (triangle-attention bias, on every rank)
         + 3 * 1024 * N * 64 * 4 B      (MSA embedding and its updates)
         + 4 GiB                        (weights, CUDA context, tiles)

These are byte counts, so they hold on any GPU; the last term varies a little
with the CUDA stack. Run time depends on the hardware and is not estimated: it
grows as about N³ / P, the trunk in proportion to recycles + 1.
"""

import argparse

from openfold3.tiled.layout import padded

# Channel-equivalents of N_pad² fp32 per rank at each stage's peak:
# trunk: z, zᵀ or the template accumulator, slot and its transpose (fitted 449);
# diffusion: 24 x 16 cached biases + atom pair panel (z moved to host);
# confidence: per-sample z, its transpose and the 64-channel PDE logits.
CHANNELS = {"trunk": 450, "diffusion": 400, "confidence": 330}
BIAS_CHANNELS = 24 * 16  # of diffusion's: the cache that moves to host if short


def estimate(n: int, p: int) -> dict:
    """Peak GiB per rank, per stage, for ``n`` tokens on ``p`` ranks."""
    sq = padded(n) ** 2 * 4
    fixed = 4 * sq + 3 * 1024 * n * 64 * 4 + 4 * 2**30
    return {k: (c * sq / p + fixed) / 2**30 for k, c in CHANNELS.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="run_openfold plan-tiled", description=__doc__.split("\n\n")[0]
    )
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--gpu_mem", type=float, required=True, help="usable GiB per GPU")
    ap.add_argument("--gpus_per_node", type=int, help="print a node layout too")
    ap.add_argument("--max_p", type=int, default=64)
    a = ap.parse_args(argv)
    print(f"{a.tokens} tokens, {a.gpu_mem:g} GiB usable per GPU")
    head = ("P", "trunk GiB", "diff GiB", "conf GiB", "fits")
    print(" ".join(f"{h:>{w}}" for h, w in zip(head, (3, 10, 9, 9, 5))))
    best = None
    for p in range(1, a.max_p + 1):
        e = estimate(a.tokens, p)
        # The diffusion bias cache moves to host memory when the GPU is short.
        fits = max(e["trunk"], e["confidence"]) <= a.gpu_mem
        host = BIAS_CHANNELS * padded(a.tokens) ** 2 * 4 / p / 2**30
        spill = fits and e["diffusion"] > a.gpu_mem
        print(
            f"{p:>3} {e['trunk']:>10.1f} {e['diffusion']:>9.1f} "
            f"{e['confidence']:>9.1f} {'yes' if fits else 'no':>5}"
            + (f"  (diffusion bias cache: {host:.0f} GiB host memory)" if spill else "")
        )
        best = best or (p if fits else None)
    if best is None:
        print(f"no P up to {a.max_p} fits")
        return
    msg = f"\nsmallest P that fits: {best} GPUs (more run faster)"
    if a.gpus_per_node:
        nodes = -(-best // a.gpus_per_node)
        msg += f", e.g. {nodes} node(s) x {min(best, a.gpus_per_node)} GPUs each"
    print(msg)


if __name__ == "__main__":
    main()
