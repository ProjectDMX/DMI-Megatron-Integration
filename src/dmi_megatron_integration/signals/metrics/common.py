"""Row identity, grouping and seeding shared by the metric transforms."""

from __future__ import annotations

import hashlib

# One captured sample of one execution; layer and token range are not part of it.
SAMPLE_KEYS = (
    "model_id", "phase", "global_batch_id", "attempt_id", "dp_rank",
    "microbatch_id", "sample_index", "dataset_id",
)


def sample_identity(row) -> tuple:
    return tuple(row[name] for name in SAMPLE_KEYS)


def load_groups(groups) -> dict:
    """``groups`` itself, or the ``groups`` mapping of a YAML file at that path."""
    if isinstance(groups, str):
        import yaml
        with open(groups) as stream:
            groups = (yaml.safe_load(stream) or {}).get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups must map group names to dataset_id lists")
    return groups


def group_members(identities, groups) -> dict[str, list[tuple]]:
    """Sorted sample identities of each group, by ``dataset_id`` membership."""
    groups = load_groups(groups)
    dataset = SAMPLE_KEYS.index("dataset_id")
    ordered = sorted(identities)
    members = {}
    for name, dataset_ids in groups.items():
        wanted = {int(value) for value in dataset_ids}
        if not wanted:
            raise ValueError(f"Group {name!r} has no dataset_id")
        members[str(name)] = [identity for identity in ordered if identity[dataset] in wanted]
    return members


def phase_rows(identities) -> dict:
    """Coordinates of the evaluation a group result came from."""
    model = {identity[0] for identity in identities}
    phase = {identity[1] for identity in identities}
    if len(model) != 1 or len(phase) != 1:
        raise ValueError("A metric input mixes runs or phases")
    batches = [identity[2] for identity in identities]
    return dict(model_id=model.pop(), phase=phase.pop(),
                global_batch_id_start=min(batches), global_batch_id_end=max(batches) + 1)


def seed_from_key(key: str) -> int:
    """The first eight little-endian bytes of SHA-256 of ``key``."""
    if not isinstance(key, str) or not key:
        raise ValueError("Seed keys must be nonempty strings")
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
