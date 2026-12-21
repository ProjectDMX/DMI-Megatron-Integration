"""Spectrum of one optimizer step's change of the attention bilinear form.

Per layer, head and window (snapshot t-1 -> t), with W from snapshot t-1:
  D2 = dWq^T Wk + Wq^T dWk   (hidden x hidden, rank <= 2 * head_dim)
singular values via the compressed core: A = [dWq^T | Wq^T], B = [Wk^T | dWk^T],
D2 = A B^T, A = Qa Ra, B = Qb Rb  =>  sv(D2) = sv(Ra Rb^T).
p_i = s_i^2 / sum s^2 over s > s_max * eps * hidden;  H = -sum p ln p (nats);
erank = e^H. Layer value = mean over heads.
"""

from __future__ import annotations

import math

import torch

EPS = torch.finfo(torch.float64).eps


def entropy(s, dim):
    s = s[s > s.max() * EPS * dim] if s.numel() and s.max() > 0 else s[:0]
    if s.numel() == 0:
        return float('nan')
    p = s.square() / s.square().sum()
    return float(-(p * p.log()).sum())


def spectra(q0, k0, q1, k1, *, heads):
    """Per-head bilinear-form entropies for Q/K ``[heads * head_dim, hidden]``.

    K may have fewer groups than Q has heads (grouped-query attention); Q head
    ``h`` pairs with K group ``h // (heads // groups)``.
    """
    head_dim = q0.shape[0] // heads
    if head_dim * heads != q0.shape[0] or k0.shape[0] % head_dim:
        raise ValueError(f"Q/K shapes {tuple(q0.shape)}, {tuple(k0.shape)} do not split into {heads} heads")
    groups = k0.shape[0] // head_dim
    if heads % groups:
        raise ValueError(f"{heads} query heads cannot share {groups} key groups")
    hidden = q0.shape[1]

    def per_head(weight, count):
        weight = weight.double().reshape(count, head_dim, -1)
        return weight.repeat_interleave(heads // count, dim=0) if count != heads else weight

    q0, q1 = per_head(q0, heads), per_head(q1, heads)
    k0, k1 = per_head(k0, groups), per_head(k1, groups)
    dq, dk = q1 - q0, k1 - k0
    a = torch.cat([dq, q0], dim=1).transpose(1, 2)            # H x hidden x 2*head_dim
    b = torch.cat([k0, dk], dim=1).transpose(1, 2)
    ra = torch.linalg.qr(a, mode='r').R
    rb = torch.linalg.qr(b, mode='r').R
    s_bi = torch.linalg.svdvals(ra @ rb.transpose(1, 2))
    return [entropy(s_bi[h], hidden) for h in range(heads)]


def _weights(rows):
    found = {}
    for row in rows:
        name = row['act_name']
        if name not in ('query_projection_weight', 'key_projection_weight'):
            continue
        key = (int(row['layer_no']), name)
        if key in found:
            raise ValueError(f'Duplicate {name} for layer {key[0]}')
        found[key] = row
    return found


def qk_update_spectrum(current_rows, previous_rows, *, num_attention_heads):
    """Signal transform: per-layer mean entropy and effective rank of the update.

    Inputs are complete Q/K matrices (``merge_weight_shards`` output) of the
    root iteration and of the previous iteration. Without a previous snapshot
    (first iteration after start or resume) there is no output; a skipped
    update gives NaN.
    """
    current, previous = _weights(current_rows), _weights(previous_rows)
    if not previous:
        return ([],)
    if set(current) != set(previous):
        raise ValueError('The previous snapshot does not hold the same Q/K weights')
    layers = sorted({layer for layer, _ in current})
    output = []
    for layer in layers:
        try:
            q1, k1 = current[(layer, 'query_projection_weight')], current[(layer, 'key_projection_weight')]
            q0, k0 = previous[(layer, 'query_projection_weight')], previous[(layer, 'key_projection_weight')]
        except KeyError as exc:
            raise ValueError(f'Layer {layer} needs both Q and K weights') from exc
        values = spectra(q0['value'], k0['value'], q1['value'], k1['value'], heads=num_attention_heads)
        output.append(dict(
            model_id=q1['model_id'], global_batch_id=int(q1['global_batch_id']),
            attempt_id=int(q1['attempt_id']), layer_no=layer,
            entropy=sum(values) / len(values),
            effective_rank=sum(math.exp(h) for h in values) / len(values)))
    return (output,)
