"""Linear CKA between the outputs of two experts on the tokens both process."""

from __future__ import annotations

import itertools

import torch

from ...materialization.reconstruction import regroup_ep_by_expert
from ..definition import Row

ROUTING_KEYS = (
    'model_id', 'phase', 'global_batch_id', 'attempt_id', 'microbatch_id',
    'layer_no', 'dp_rank', 'dataset_id', 'sample_index',
)


def cka(x, y):
    """Gram-form linear CKA in float64; None below three tokens or for zero variance."""
    if len(x) < 3:
        return None
    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    a = x @ x.T
    b = y @ y.T
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den else None


def expert_output_cka(expert_rows, routing_weight_rows, *, expert_pairs=None):
    """Signal transform: CKA of unweighted expert outputs per layer and expert pair.

    ``expert_rows`` come from ``reconstruct_expert_outputs`` and
    ``routing_weight_rows`` from ``merge_routing_shards`` over
    ``router_topk_weights``. Each output is divided by its routing weight, then
    the two experts' outputs are compared on the tokens routed to both.
    ``expert_pairs`` limits the pairs; by default every pair is compared.
    """
    weights = {}
    for row in routing_weight_rows:
        key = tuple(row[name] for name in ROUTING_KEYS)
        if key in weights:
            raise ValueError(f'Duplicate routing weights for {key}')
        weights[key] = row
    by_layer = {}
    for row in expert_rows:
        key = tuple(row[name] for name in ROUTING_KEYS)
        weight = weights.get(key)
        if weight is None:
            raise ValueError(f'No routing weights for {key}')
        if list(range(weight['token_start'], weight['token_end'])) != list(row['token_indices']):
            raise ValueError(f'Routing weights and expert outputs cover different tokens for {key}')
        unweighted = Row(row, weighted_outputs=row['weighted_outputs'] / weight['value'].unsqueeze(-1))
        by_layer.setdefault(int(row['layer_no']), []).append(unweighted)
    output = []
    for layer, rows in sorted(by_layer.items()):
        experts = regroup_ep_by_expert(rows)
        pairs = expert_pairs if expert_pairs is not None else itertools.combinations(sorted(experts), 2)
        for a, b in pairs:
            left = dict(zip(experts[a]['token_ids'], experts[a]['outputs'])) if a in experts else {}
            right = dict(zip(experts[b]['token_ids'], experts[b]['outputs'])) if b in experts else {}
            shared = sorted(left.keys() & right.keys())
            score = None
            if shared:
                score = cka(torch.stack([left[k] for k in shared]), torch.stack([right[k] for k in shared]))
            first = rows[0]
            output.append(dict(model_id=first['model_id'], global_batch_id=int(first['global_batch_id']),
                               attempt_id=int(first['attempt_id']), layer_no=layer,
                               expert_a=int(a), expert_b=int(b), tokens=len(shared), cka=score))
    return (output,)
