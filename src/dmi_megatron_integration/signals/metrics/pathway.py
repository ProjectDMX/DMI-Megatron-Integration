"""Routing-pathway edit distance between validation rows."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .common import group_members, phase_rows, sample_identity


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(shifted, dtype=np.float32)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def pathway_strings(mean_weights: np.ndarray, threshold: float) -> tuple[list[str], np.ndarray]:
    """Per row: per layer, the smallest expert set reaching ``threshold``.

    ``mean_weights`` is ``[rows, layers, experts]``. Expert IDs are joined
    with ``,`` and layers with ``-``.
    """
    rows, layers, experts = mean_weights.shape
    pathways = []
    selected_counts = np.zeros((rows, layers), dtype=np.uint8)
    for sample_index in range(rows):
        layer_paths = []
        for layer in range(layers):
            weights = mean_weights[sample_index, layer]
            order = np.argsort(-weights, kind="stable")
            cumulative = np.cumsum(weights[order], dtype=np.float64)
            count = int(np.searchsorted(cumulative, threshold, side="left") + 1)
            count = min(count, experts)
            selected_counts[sample_index, layer] = count
            layer_paths.append(",".join(str(int(expert)) for expert in order[:count]))
        pathways.append("-".join(layer_paths))
    return pathways, selected_counts


def exact_pairwise_distance(pathways: list[str], workers: int = 1) -> tuple[float | None, int]:
    """Mean character-level Levenshtein distance over all row pairs."""
    try:
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein
    except ImportError as exc:
        raise ImportError(
            "The pathway metric needs rapidfuzz; install the integration's metrics extra"
        ) from exc
    sample_count = len(pathways)
    pair_count = sample_count * (sample_count - 1) // 2
    if not pair_count:
        return None, 0
    # Work in blocks so a large group never requires an unbounded square matrix.
    total = np.uint64(0)
    block = 128
    for start in range(0, sample_count, block):
        stop = min(start + block, sample_count)
        distances = process.cdist(
            pathways[start:stop],
            pathways,
            scorer=Levenshtein.distance,
            dtype=np.uint16,
            workers=workers,
        )
        for local_index, row in enumerate(distances):
            global_index = start + local_index
            total += row[global_index + 1 :].sum(dtype=np.uint64)
    return float(total) / pair_count, pair_count


def mean_router_probabilities(router_rows) -> dict[tuple, dict[int, np.ndarray]]:
    """Per sample and layer: the token mean of the softmax over raw router logits."""
    means: dict[tuple, dict[int, np.ndarray]] = defaultdict(dict)
    for row in router_rows:
        layer = int(row["layer_no"])
        identity = sample_identity(row)
        if layer in means[identity]:
            raise ValueError(f"Duplicate router logits for sample {identity}, layer {layer}")
        logits = row["value"].float().numpy()
        means[identity][layer] = stable_softmax(logits).sum(axis=0, dtype=np.float64) / len(logits)
    return means


def pathway_distance(router_rows, *, groups, threshold=0.7, workers=1):
    """Signal transform: mean pairwise pathway edit distance per dataset group.

    ``router_rows`` are complete per-sample router logits (``merge_token_shards``
    output with ``act_name = router_logits``) of one evaluation. ``groups`` maps
    a group name to its ``dataset_id`` list. Rows of a group's datasets are
    compared pairwise, including pairs across datasets.
    """
    means = mean_router_probabilities(router_rows)
    layer_sets = {tuple(sorted(layers)) for layers in means.values()}
    if len(layer_sets) > 1:
        raise ValueError("Router logits do not cover the same layers for every sample")
    if not means:
        return ([],)
    coordinates = phase_rows(list(means))
    output = []
    for name, identities in group_members(means, groups).items():
        pathways = []
        if identities:
            layers = sorted(means[identities[0]])
            stacked = np.stack([[means[i][layer] for layer in layers] for i in identities])
            pathways, _ = pathway_strings(stacked, threshold)
        distance, pairs = exact_pairwise_distance(pathways, workers)
        output.append(dict(coordinates, group=name, pathway_distance=distance,
                           rows=len(pathways), pairs=pairs))
    return (output,)
