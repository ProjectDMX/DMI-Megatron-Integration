"""Pure metric computations used by training payload materialization."""

from __future__ import annotations

from typing import Sequence

import torch


def coefficient_of_variation(values: torch.Tensor) -> float:
    values_f = values.to(torch.float64)
    mean = float(values_f.mean().item()) if values_f.numel() else 0.0
    if mean == 0.0:
        return 0.0
    return float(values_f.std(unbiased=False).item() / mean)


def pathway_consistency(
    data: torch.Tensor,
    layers: list[int],
    router_weights: dict[int, torch.Tensor],
    *,
    eps: float,
) -> torch.Tensor:
    """Compute the mapped adjacent-layer routing-transition metric."""

    missing = [layer for layer in layers if layer not in router_weights]
    if missing:
        raise ValueError(f"Missing router weights for layers: {missing}")
    if len(layers) < 2:
        raise ValueError("Pathway consistency requires at least two layers")
    mapped_routing_vectors = []
    for layer_index, layer_no in enumerate(layers):
        weights = router_weights[layer_no].float()
        if weights.shape[0] != data.shape[-1]:
            raise ValueError(
                f"Router weight expert dim mismatch for layer {layer_no}: "
                f"weights={tuple(weights.shape)}, data={tuple(data.shape)}"
            )
        mapped_routing_vectors.append(data[:, layer_index, :].float() @ weights)
    stacked = torch.stack(mapped_routing_vectors, dim=1)
    cosine = torch.nn.functional.cosine_similarity(
        stacked[:, :-1, :],
        stacked[:, 1:, :],
        dim=-1,
        eps=eps,
    )
    denominator = cosine.max(dim=1, keepdim=True).values + eps
    return 1.0 - (cosine / denominator).mean(dim=1)


def materialize_pathway_windows(
    *,
    model_id: str,
    run_name: str,
    phase: str,
    completed_iteration_ids: Sequence[int],
    consistency_eps: float,
    consistency_by_dataset_iteration: dict[tuple[int, int], list[float]],
    window_sizes: Sequence[int],
) -> list[tuple[object, ...]]:
    iteration_ids = [int(value) for value in completed_iteration_ids]
    if not iteration_ids:
        raise ValueError("completed_iteration_ids must not be empty")
    if iteration_ids != sorted(set(iteration_ids)):
        raise ValueError("completed_iteration_ids must be sorted and unique")
    iteration_set = set(iteration_ids)
    for dataset_id, iteration_id in consistency_by_dataset_iteration:
        if dataset_id < -1:
            raise RuntimeError(f"Invalid pathway dataset_id: {dataset_id}")
        if iteration_id not in iteration_set:
            raise RuntimeError(
                f"Pathway data references incomplete iteration {iteration_id}"
            )
    represented_iterations = {
        iteration_id
        for _dataset_id, iteration_id in consistency_by_dataset_iteration
    }
    if represented_iterations != iteration_set:
        raise RuntimeError("Pathway sample coverage is incomplete")

    consistency_rows = []
    for window_size in window_sizes:
        if window_size <= 0:
            raise ValueError(f"Invalid pathway window size {window_size}")
        for end_index, window_end in enumerate(iteration_ids):
            start_index = max(0, end_index - window_size + 1)
            window_iterations = iteration_ids[start_index : end_index + 1]
            window_iteration_set = set(window_iterations)
            dataset_ids = sorted(
                {
                    dataset_id
                    for dataset_id, iteration_id in consistency_by_dataset_iteration
                    if iteration_id in window_iteration_set
                }
            )
            for dataset_id in dataset_ids:
                sample_scores: list[float] = []
                for iteration_id in window_iterations:
                    key = (dataset_id, iteration_id)
                    sample_scores.extend(
                        consistency_by_dataset_iteration.get(key, ())
                    )
                if not sample_scores:
                    raise RuntimeError(
                        f"Pathway window {window_iterations[0]}..{window_end} "
                        f"for dataset_id={dataset_id} has inconsistent samples"
                    )
                consistency_sum = float(sum(sample_scores))
                consistency_rows.append(
                    (
                        model_id,
                        run_name,
                        phase,
                        window_end,
                        dataset_id,
                        window_size,
                        len(window_iterations),
                        window_iterations[0],
                        window_end,
                        len(sample_scores),
                        consistency_sum,
                        consistency_sum / len(sample_scores),
                        float(consistency_eps),
                    )
                )
    return consistency_rows
