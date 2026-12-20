"""Local intrinsic dimension (TwoNN) and participation ratio of hidden states."""

from __future__ import annotations

import numpy as np
import torch

from .common import load_groups, phase_rows, sample_identity, seed_from_key

DISCARD = 0.1


def twonn(hidden, neighbors: int = 128, device: str = "cpu") -> np.ndarray:
    """Per-point TwoNN estimates within each point's ``neighbors`` neighborhood."""
    x_np = np.ascontiguousarray(hidden, dtype=np.float32)
    with torch.inference_mode():
        x = torch.from_numpy(x_np).to(device)
        norms = (x * x).sum(1)
        distance = norms[:, None] + norms[None, :] - 2 * (x @ x.T)
        distance.clamp_(min=0).fill_diagonal_(float("inf"))
        neighborhoods = distance.topk(neighbors, dim=1, largest=False, sorted=True).indices
        del distance, norms
        retained = int(neighbors * (1 - DISCARD))
        y = -torch.log1p(-torch.arange(retained, device=x.device, dtype=torch.float64) / neighbors)
        eye = torch.eye(neighbors, device=x.device, dtype=torch.bool)[None]
        values = []
        for start in range(0, len(x), 128):
            local = x[neighborhoods[start:start + 128]]
            norms = (local * local).sum(2)
            local_d = norms[:, :, None] + norms[:, None, :] - 2 * torch.bmm(local, local.transpose(1, 2))
            local_d.clamp_(min=0).masked_fill_(eye, float("inf"))
            nearest = local_d.topk(2, dim=2, largest=False, sorted=True).values
            log_mu = torch.log(torch.sqrt(nearest[:, :, 1] / nearest[:, :, 0]).sort(1).values[:, :retained].double())
            values.append(((log_mu * y).sum(1) / (log_mu * log_mu).sum(1)).cpu())
        return torch.cat(values).numpy()


def participation_ratio(x) -> float:
    """``tr(G)^2 / ||G||_F^2`` of the centered float64 Gram matrix."""
    x = np.asarray(x, dtype=np.float64).copy()
    x -= x.mean(0)
    g = x @ x.T
    return float(np.trace(g) ** 2 / (g * g).sum())


def candidate_tokens(hidden, tokens=None, exclude_token_id=None):
    """Ordered ``(sample, position)`` candidates of each dataset.

    ``hidden`` maps sample identities to ``[valid_tokens, hidden]`` tensors;
    ``tokens`` maps the same identities to ``[valid_tokens]`` token IDs.
    """
    candidates: dict[int, list] = {}
    dataset = -1  # dataset_id is the last identity field
    for identity in sorted(hidden):
        count = int(hidden[identity].shape[0])
        if exclude_token_id is None:
            positions = np.arange(count)
        else:
            ids = tokens.get(identity)
            if ids is None or int(ids.shape[0]) != count:
                raise ValueError(f"Token IDs do not match the hidden-state row of {identity}")
            positions = np.flatnonzero(ids.numpy() != int(exclude_token_id))
        candidates.setdefault(identity[dataset], []).extend((identity, int(p)) for p in positions)
    return candidates


def singleton_samples(count: int, seed: int, *, lid_tokens=10000, lid_min_tokens=3000,
                      pr_tokens=1024, pr_draw=3000):
    """Candidate indices of one dataset's PR sample and LiD sample.

    The PR sample is the first ``pr_tokens`` of ``pr_draw`` draws (or of
    ``pr_tokens`` draws when there are fewer than ``pr_draw`` candidates). The
    LiD sample has ``lid_tokens`` draws, ``lid_min_tokens`` when fewer, and none
    below that. Both draws restart from ``seed``.
    """
    if count < pr_tokens:
        raise ValueError(f"{count} candidate tokens; the PR sample needs {pr_tokens}")
    small_n = pr_draw if count >= pr_draw else pr_tokens
    small = np.random.default_rng(seed).choice(count, small_n, replace=False)[:pr_tokens]
    lid_n = lid_tokens if count >= lid_tokens else lid_min_tokens if count >= lid_min_tokens else 0
    large = np.random.default_rng(seed).choice(count, lid_n, replace=False)
    return small, large


def pooled_samples(member_samples, member_counts, seed: int, *, lid_tokens=10000, pr_tokens=1024):
    """Pool members by a multivariate hypergeometric split of ``lid_tokens``.

    ``member_samples`` holds each member's own reservoir (its LiD sample, or its
    PR sample when it has none), ``member_counts`` its candidate count. Returns
    per-member reservoir indices and the PR indices into the pooled sample.
    """
    rng = np.random.default_rng(seed)
    counts = rng.multivariate_hypergeometric(list(member_counts), lid_tokens)
    selections = []
    for reservoir, count in zip(member_samples, counts):
        if count > len(reservoir):
            raise ValueError(f"A member reservoir has {len(reservoir)} tokens; {count} requested")
        selections.append(rng.choice(len(reservoir), int(count), replace=False))
    return selections, rng.choice(lid_tokens, pr_tokens, replace=False)


def lid_and_pr(hidden_rows, token_rows=None, *, groups, seed_key,
               exclude_token_id=None, neighbors=128, lid_tokens=10000, lid_min_tokens=3000,
               pr_tokens=1024, pr_draw=3000, device="cpu"):
    """Signal transform: LiD and participation ratio per dataset group.

    ``hidden_rows`` are complete per-sample final hidden states
    (``merge_token_shards`` output, ``act_name = hook_resid_final``) of one
    evaluation; ``token_rows`` the same samples' ``input_token_ids`` rows,
    needed only with ``exclude_token_id``. A one-dataset group uses that
    dataset's own samples; a larger group pools its members' LiD samples.
    ``groups`` is a mapping or the path of a YAML file with a ``groups`` key.
    Sampling seeds come from ``seed_key``: ``"<seed_key>:dataset:<dataset_id>"``
    for a dataset's own samples and ``"<seed_key>:group:<name>"`` for pooling.
    """
    groups = load_groups(groups)
    hidden = {}
    for row in hidden_rows:
        identity = sample_identity(row)
        if identity in hidden:
            raise ValueError(f"Duplicate hidden-state row for {identity}")
        hidden[identity] = row["value"]
    tokens = {}
    for row in token_rows or ():
        tokens[sample_identity(row)] = row["value"]
    if exclude_token_id is not None and token_rows is None:
        raise ValueError("exclude_token_id needs the input_token_ids rows")
    if not hidden:
        return ([],)
    coordinates = phase_rows(list(hidden))
    candidates = candidate_tokens(hidden, tokens, exclude_token_id)
    options = dict(lid_tokens=lid_tokens, lid_min_tokens=lid_min_tokens,
                   pr_tokens=pr_tokens, pr_draw=pr_draw)

    def vectors(points):
        return torch.stack([hidden[identity][position] for identity, position in points]).float().numpy()

    reservoirs = {}

    def reservoir(dataset_id):
        if dataset_id not in reservoirs:
            if dataset_id not in candidates:
                raise ValueError(f"No captured rows for dataset_id {dataset_id}")
            points = candidates[dataset_id]
            seed = seed_from_key(f"{seed_key}:dataset:{dataset_id}")
            small, large = singleton_samples(len(points), seed, **options)
            reservoirs[dataset_id] = ([points[i] for i in small], [points[i] for i in large], len(points))
        return reservoirs[dataset_id]

    output = []
    for name, dataset_ids in groups.items():
        members = sorted({int(value) for value in dataset_ids})
        if len(members) == 1:
            small, large, _ = reservoir(members[0])
            lid = float(twonn(vectors(large), neighbors, device).mean()) if large else float("nan")
            pr = participation_ratio(vectors(small))
            lid_n, pr_n = len(large), len(small)
        else:
            samples = [reservoir(member)[1] or reservoir(member)[0] for member in members]
            selections, pr_indices = pooled_samples(
                samples, [reservoir(member)[2] for member in members], seed_from_key(f"{seed_key}:group:{name}"),
                lid_tokens=lid_tokens, pr_tokens=pr_tokens)
            points = [sample[i] for sample, chosen in zip(samples, selections) for i in chosen]
            x = vectors(points)
            lid = float(twonn(x, neighbors, device).mean())
            pr = participation_ratio(x[pr_indices])
            lid_n, pr_n = len(points), len(pr_indices)
        output.append(dict(coordinates, group=str(name), lid=lid, participation_ratio=pr,
                           lid_tokens=lid_n, pr_tokens=pr_n))
    return (output,)
