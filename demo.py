"""Compare standard residuals vs (full / block) attention residuals.

Runs a 48-layer stack of fixed random sub-layers under three residual-stream
aggregation rules and measures:

  1. Carrier magnitude vs depth  -> the "pre-norm dilution" effect: with
     fixed-weight residuals the carrier state keeps growing with depth, so a
     new layer's output is progressively buried in it.
  2. Per-layer influence on the final representation -> with attention
     residuals, influence is set by learned softmax weights instead of the
     fixed weight 1 / (growing carrier norm) schedule.

Usage:
    python demo.py [--depth 48] [--dim 64] [--block-size 6] [--seed 0]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from residual_schemes import (
    LayerBank,
    run_block_attention,
    run_full_attention,
    run_standard,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=48)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed + 1)
    embedding = rng.normal(0.0, 1.0, size=args.dim)
    embedding = embedding / np.linalg.norm(embedding) * np.sqrt(args.dim)

    bank = LayerBank(args.depth, args.dim, seed=args.seed)
    std = run_standard(bank, embedding)
    full = run_full_attention(bank, embedding)
    block = run_block_attention(bank, embedding, block_size=args.block_size)
    schemes = [std, full, block]

    print(f"Depth={args.depth}  dim={args.dim}  block_size={args.block_size}\n")

    # --- 1. Carrier magnitude vs depth -------------------------------------
    print("Carrier state magnitude (the vector each layer must add to /")
    print("attend over) at selected depths:")
    header = f"{'layer':>6} | " + " | ".join(f"{s['name']:>32}" for s in schemes)
    print(header)
    print("-" * len(header))
    for layer in range(7, args.depth, 8):
        row = f"{layer + 1:>6} | " + " | ".join(
            f"{s['carrier_norms'][layer]:>32.2f}" for s in schemes
        )
        print(row)
    growth = std["carrier_norms"][-1] / std["carrier_norms"][0]
    print(
        f"\nStandard residual carrier grew {growth:.1f}x from layer 1 to "
        f"layer {args.depth}; attention residual carriers stay bounded because"
    )
    print("softmax weights form a convex combination of layer outputs.\n")

    # --- 2. Dilution of a fresh contribution --------------------------------
    print("Standard residuals: size of each new output relative to the")
    print("carrier it is added to (fresh-contribution ratio):")
    for layer in [0, 7, 23, args.depth - 1]:
        print(f"  layer {layer + 1:>3}: {std['fresh_ratio'][layer]:.3f}")
    print(
        "  -> later layers must shout louder (produce larger outputs) to have"
        " the same relative effect.\n"
    )

    # --- 3. Influence on the final representation ---------------------------
    print("Share of the final representation contributed by each layer")
    print("(sensitivity-weighted magnitude, higher = more influence):")
    probe = [0, args.depth // 4 - 1, args.depth // 2 - 1, args.depth - 1]
    print(f"{'layer':>6} | {'standard':>10} | {'full attn':>10} | {'block attn':>10}")
    for layer in probe:
        print(
            f"{layer + 1:>6} | {std['influence'][layer]:>10.4f} |"
            f" {full['influence'][layer]:>10.4f} |"
            f" {block['influence'][layer]:>10.4f}"
        )
    top_full = int(np.argmax(full["influence"])) + 1
    print(
        f"\nWith full attention residuals the most influential layer is chosen"
        f" by the softmax (here: layer {top_full}), not forced to be whichever"
    )
    print("output happens to be largest inside an ever-growing sum.\n")

    # --- Plot ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    depths = np.arange(1, args.depth + 1)
    for s in schemes:
        axes[0].plot(depths, s["carrier_norms"], label=s["name"])
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("carrier state L2 norm")
    axes[0].set_title("Carrier magnitude vs depth")
    axes[0].legend(fontsize=8)

    for s in schemes:
        axes[1].plot(depths, s["influence"], label=s["name"])
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("influence on final representation")
    axes[1].set_title("Per-layer influence on the final state")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = "attention_residuals.png"
    fig.savefig(out_path, dpi=130)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
