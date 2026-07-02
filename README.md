# attention-residuals-demo

A small numpy experiment comparing three ways to aggregate layer outputs in a
deep residual stream:

1. **Standard pre-norm residuals** — every sub-layer output is added to the
   hidden state with a fixed weight of 1, so the hidden state at layer *L* is
   the equal-weighted sum of all previous outputs plus the embedding.
2. **Full attention residuals** — each layer owns a query vector and uses
   softmax attention over *all* previous layer outputs (and the embedding) to
   decide how much weight each one gets. Weights become selective instead of
   uniformly 1.
3. **Block attention residuals** — a practical compromise: consecutive layers
   are grouped into blocks, outputs are summed with plain residuals *within*
   a block, and attention combines representations *across* blocks. The raw
   embedding stays available as a separate source, so any layer can reach back
   to the original input. Memory/communication cost drops from
   O(num_layers) to O(num_blocks).

## Why this matters

With fixed-weight residuals, the hidden state's magnitude keeps growing with
depth. A new layer's output is added to an already-massive accumulator, so its
*relative* contribution shrinks — deeper layers must produce increasingly
large outputs just to have any influence. This is often called **pre-norm
dilution**, and it is the depth-dimension analogue of an RNN cramming all past
tokens into one state: residual connections cram all past *layers* into one
state. Attention residuals apply the transformer's own fix (replace uniform
accumulation with selective attention) along the depth axis instead of the
sequence axis; the idea appears in Kimi's recent work on residual connections
in large language models.

This repo does not train anything. It isolates the *aggregation rule* using a
48-layer stack of fixed random sub-layers and measures two things:

- **Carrier magnitude vs depth** — the standard residual carrier grows like
  the square root of depth (uncorrelated outputs), while attention carriers
  stay bounded because softmax weights form a convex combination.
- **Per-layer influence on the final representation** — sensitivity-weighted
  magnitude of each layer's output in the final state. Standard residuals give
  every layer sensitivity 1 divided by a growing norm; attention residuals let
  the softmax concentrate influence on whichever layers are useful.

## Code map

| File | Purpose |
| --- | --- |
| `residual_schemes.py` | `LayerBank` (fixed random sub-layers + queries), `attention_combine` (softmax over sources), and the three forward passes: `run_standard`, `run_full_attention`, `run_block_attention`. Each returns carrier norms and per-layer influence. |
| `demo.py` | CLI entry point. Runs all three schemes on the same layer bank, prints comparison tables, and saves `attention_residuals.png` with the two diagnostic plots. |
| `requirements.txt` | numpy + matplotlib. |

## How the schemes relate

```mermaid
flowchart LR
    E[token embedding] --> A[standard residual\nh = h + f_l norm h]
    E --> B[full attention residual\nquery attends over all\nprevious layer outputs]
    E --> C[block attention residual\nsum inside blocks,\nattend across blocks]
    A --> M[metrics: carrier norm,\nfresh-contribution ratio,\nper-layer influence]
    B --> M
    C --> M
    M --> P[attention_residuals.png\n+ console tables]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py
# options:
python demo.py --depth 96 --dim 128 --block-size 8 --seed 3
```

Expected behaviour: the standard-residual carrier norm climbs steadily with
depth while both attention variants stay flat, and the per-layer influence
curve for standard residuals decays roughly like 1/sqrt(layer) while attention
residuals distribute influence according to the softmax weights.

## Upstream

- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
