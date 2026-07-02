"""Aggregation schemes for the residual stream of a deep transformer-like stack.

Three ways to combine the outputs of L stacked sub-layers:

1. Standard pre-norm residuals: every layer output is added to a running
   carrier state with a fixed weight of 1. The carrier is the equal-weighted
   sum of all previous outputs (plus the token embedding).

2. Full attention residuals: instead of a fixed-weight sum, each layer owns a
   query vector and attends (softmax) over ALL previous layer outputs plus the
   embedding to build its input. Weights are learned/input-dependent in a real
   model; here they come from fixed random queries, which is enough to study
   the signal-scale behaviour of the aggregation rule itself.

3. Block attention residuals: layers are grouped into blocks. Inside a block,
   outputs are summed with standard residuals (cheap, local). Across blocks,
   attention selectively combines block-level representations. The raw
   embedding is always available as a separate source, so any layer can reach
   back to the original input. This keeps memory/communication cost at
   O(num_blocks) instead of O(num_layers).

The layer functions themselves are fixed random maps f_l(x) = tanh(x @ W_l);
we are not training anything, only measuring how each aggregation rule treats
signal magnitude and per-layer influence as depth grows.
"""

from __future__ import annotations

import numpy as np


def rms_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Root-mean-square normalisation (as used by pre-norm transformers)."""
    return x / np.sqrt(np.mean(x**2) + eps)


class LayerBank:
    """A stack of fixed random layer functions plus per-layer query vectors."""

    def __init__(self, depth: int, dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.depth = depth
        self.dim = dim
        self.weights = [
            rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, dim)) for _ in range(depth)
        ]
        # One query per layer plus one final readout query.
        self.queries = [rng.normal(0.0, 1.0, size=dim) for _ in range(depth + 1)]

    def f(self, layer: int, x: np.ndarray) -> np.ndarray:
        """Apply sub-layer `layer` to (already normalised) input x."""
        return np.tanh(x @ self.weights[layer])


def attention_combine(query: np.ndarray, sources: list[np.ndarray], dim: int):
    """Softmax-attention over a list of source vectors (keys == values).

    Returns (combined_vector, weights). Weights sum to 1, so the combination
    is convex: its magnitude can never exceed the largest source magnitude.
    """
    keys = np.stack(sources)
    scores = keys @ query / np.sqrt(dim)
    scores = scores - scores.max()
    weights = np.exp(scores)
    weights = weights / weights.sum()
    return weights @ keys, weights


def run_standard(bank: LayerBank, embedding: np.ndarray) -> dict:
    """Standard pre-norm residual stream: h_l = h_{l-1} + f_l(norm(h_{l-1}))."""
    h = embedding.copy()
    carrier_norms = []
    outputs = []
    for layer in range(bank.depth):
        out = bank.f(layer, rms_norm(h))
        outputs.append(out)
        h = h + out
        carrier_norms.append(np.linalg.norm(h))
    final = h
    final_norm = np.linalg.norm(final)
    # Sensitivity of the final state to each o_j is exactly 1 (fixed weight),
    # so layer j's share of the final representation is ||o_j|| / ||h_L||.
    influence = [np.linalg.norm(o) / final_norm for o in outputs]
    # Fresh-contribution ratio: how big is the new output relative to the
    # carrier it is added to? This is the "dilution" curve.
    fresh = [
        np.linalg.norm(outputs[j]) / carrier_norms[j] for j in range(bank.depth)
    ]
    return {
        "name": "standard residual",
        "carrier_norms": np.array(carrier_norms),
        "influence": np.array(influence),
        "fresh_ratio": np.array(fresh),
        "final_norm": final_norm,
    }


def run_full_attention(bank: LayerBank, embedding: np.ndarray) -> dict:
    """Full attention residuals: each layer attends over all prior outputs."""
    sources = [embedding.copy()]
    carrier_norms = []
    for layer in range(bank.depth):
        x, _ = attention_combine(bank.queries[layer], sources, bank.dim)
        carrier_norms.append(np.linalg.norm(x))
        out = bank.f(layer, rms_norm(x))
        sources.append(out)
    final, weights = attention_combine(bank.queries[-1], sources, bank.dim)
    final_norm = np.linalg.norm(final)
    # Sensitivity of the final state to source j is its attention weight a_j,
    # so layer j's share is a_j * ||o_j|| / ||final||. Index 0 is the embedding.
    influence = np.array(
        [
            weights[j] * np.linalg.norm(sources[j]) / final_norm
            for j in range(1, len(sources))
        ]
    )
    return {
        "name": "full attention residual",
        "carrier_norms": np.array(carrier_norms),
        "influence": influence,
        "readout_weights": weights,
        "final_norm": final_norm,
    }


def run_block_attention(
    bank: LayerBank, embedding: np.ndarray, block_size: int = 6
) -> dict:
    """Block attention residuals: sum within blocks, attend across blocks.

    Sources visible to a layer: the raw embedding, every completed block sum,
    and the partial sum of the current block (so local flow is not lost).
    """
    completed = [embedding.copy()]  # embedding + finished block sums
    partial = np.zeros(bank.dim)
    carrier_norms = []
    outputs = []
    for layer in range(bank.depth):
        sources = list(completed)
        if np.linalg.norm(partial) > 0:
            sources.append(partial)
        x, _ = attention_combine(bank.queries[layer], sources, bank.dim)
        carrier_norms.append(np.linalg.norm(x))
        out = bank.f(layer, rms_norm(x))
        outputs.append(out)
        partial = partial + out
        if (layer + 1) % block_size == 0:
            completed.append(partial)
            partial = np.zeros(bank.dim)
    sources = list(completed)
    if np.linalg.norm(partial) > 0:
        sources.append(partial)
    final, weights = attention_combine(bank.queries[-1], sources, bank.dim)
    final_norm = np.linalg.norm(final)
    # Block-level influence (index 0 of `weights` is the embedding).
    block_influence = np.array(
        [
            weights[j] * np.linalg.norm(sources[j]) / final_norm
            for j in range(1, len(sources))
        ]
    )
    # Per-layer influence: block weight scaled by the layer's share of its
    # block sum (sensitivity through a plain sum inside the block is 1).
    influence = []
    for layer in range(bank.depth):
        block = layer // block_size
        block_vec = sources[block + 1]
        share = np.linalg.norm(outputs[layer]) / np.linalg.norm(block_vec)
        influence.append(weights[block + 1] * share)
    return {
        "name": f"block attention residual (block={block_size})",
        "carrier_norms": np.array(carrier_norms),
        "influence": np.array(influence),
        "block_influence": block_influence,
        "final_norm": final_norm,
    }
