from __future__ import annotations

import argparse

import pytest
import torch

import tools.materialization.clickhouse as materializer


def _args(**overrides) -> argparse.Namespace:
    values = {
        "model_id": "training-run",
        "run_name": "analysis",
        "phase": "train",
        "expected_train_iters": 2,
        "expected_layer_count": 2,
        "expected_expert_count": 2,
        "expected_samples_per_iteration": 2,
        "consistency_eps": 1e-8,
        "pathway_window_size": [1],
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_materializer_rejects_payload_iteration_without_status() -> None:
    valid_identity = (-1, -1, -1, -1, -1, 0, 1, 0, -1)

    class FakeClient:
        def __init__(self):
            self.responses = [
                [(1, 0, 1, *valid_identity)],
                [(1,), (2,)],
                [],
                [],
            ]

        def execute(self, _query, _params, settings=None):
            assert settings == {"strings_as_bytes": 1}
            return self.responses.pop(0)

    args = _args(raw_db="raw", raw_table="training_payload")
    with pytest.raises(RuntimeError, match=r"no accepted attempt status: \[2\]"):
        materializer._read_accepted_attempts(FakeClient(), args)


def test_iteration_loss_materialization_is_exactly_token_weighted() -> None:
    args = _args()
    float_rows = [
        ("lm_per_sample_loss", "fwd", "train", 1, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 2.0),
        ("lm_per_sample_loss", "fwd", "train", 1, 0, 0, 1, -1, 0, 0, 1, 0, 0, 0, 4.0),
        ("grad_norm", "iter", "train", 1, -1, -1, -1, -1, -1, 0, 1, 0, 0, -1, 3.5),
    ]
    int_rows = [
        (
            "lm_per_sample_loss_token_count",
            "fwd",
            "train",
            1,
            0,
            0,
            0,
            -1,
            0,
            0,
            1,
            0,
            0,
            0,
            1,
        ),
        (
            "lm_per_sample_loss_token_count",
            "fwd",
            "train",
            1,
            0,
            0,
            1,
            -1,
            0,
            0,
            1,
            0,
            0,
            0,
            3,
        ),
    ]

    loss_rows = materializer._materialize_iteration_loss_from_samples(
        float_rows, int_rows, args
    )
    grad_rows = materializer._materialize_direct_iteration_scalars(float_rows, args)

    assert loss_rows[0][5:] == ("lm_loss_iteration", 3.5)
    assert grad_rows[0][5:] == ("grad_norm", 3.5)


def test_iteration_loss_rejects_duplicate_rerun_coordinates() -> None:
    args = _args()
    mean = (
        "lm_per_sample_loss",
        "fwd",
        "train",
        1,
        0,
        0,
        0,
        -1,
        0,
        0,
        1,
        0,
        0,
        0,
        2.0,
    )
    count = (
        "lm_per_sample_loss_token_count",
        "fwd",
        "train",
        1,
        0,
        0,
        0,
        -1,
        0,
        0,
        1,
        0,
        0,
        0,
        2,
    )

    with pytest.raises(RuntimeError, match="Duplicate lm_per_sample_loss raw row"):
        materializer._materialize_iteration_loss_from_samples(
            [mean, mean], [count], args
        )


def test_expert_load_materialization_derives_counts_and_summary() -> None:
    args = _args()
    counts = {
        ("pre_drop_token_count", "train", 1, 0, 0): torch.tensor([6, 2]),
        ("post_drop_token_count", "train", 1, 0, 0): torch.tensor([4, 0]),
    }

    load_rows, summary_rows = materializer._materialize_expert_load(counts, args)

    assert [row[7:] for row in load_rows] == [
        ("pre_drop", 6),
        ("pre_drop", 2),
        ("post_drop", 4),
        ("post_drop", 0),
        ("dropped", 2),
        ("dropped", 2),
    ]
    assert summary_rows[0][6:] == (1, 1, 1.0, 1.0, 0.5)


def test_router_entropy_materialization_averages_samples() -> None:
    args = _args()
    rows = [
        ("router_token_entropy_mean", "fwd", "train", 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.5),
        ("router_token_entropy_mean", "fwd", "train", 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1.5),
    ]

    result = materializer._materialize_router_entropy(rows, args)

    assert result == [("training-run", "analysis", "train", 1, 1, 0, 1.0)]


def test_window_20_materialization_grows_then_slides() -> None:
    args = _args(expected_train_iters=21, pathway_window_size=[1, 20])
    consistency = {
        (0, iteration): [float(iteration), float(iteration) + 0.5]
        for iteration in range(1, 22)
    }

    consistency_rows = materializer._materialize_pathway_windows(
        args,
        completed_iteration_ids=range(1, 22),
        consistency_by_dataset_iteration=consistency,
        window_sizes=(1, 20),
    )
    assert len(consistency_rows) == 42

    rolling_consistency = consistency_rows[21:]
    assert rolling_consistency[0][3:10] == (1, 0, 20, 1, 1, 1, 2)
    assert rolling_consistency[19][3:10] == (20, 0, 20, 20, 1, 20, 40)
    assert rolling_consistency[20][3:10] == (21, 0, 20, 20, 2, 21, 40)


def test_pathway_windows_never_construct_cross_dataset_pairs() -> None:
    args = _args(expected_train_iters=2, pathway_window_size=[2])
    consistency = {
        (0, 1): [0.1],
        (1, 1): [0.2],
        (0, 2): [0.3],
    }

    consistency_rows = materializer._materialize_pathway_windows(
        args,
        completed_iteration_ids=(1, 2),
        consistency_by_dataset_iteration=consistency,
        window_sizes=(2,),
    )

    consistency_by_key = {(row[3], row[4]): row for row in consistency_rows}
    assert consistency_by_key[(2, 1)][9] == 1
    assert consistency_by_key[(2, 1)][10:12] == (0.2, 0.2)


def test_pathway_materialization_writes_only_consistency_rows() -> None:
    import tools.materialization.metrics as metrics

    rows = metrics.materialize_pathway_windows(
        model_id="training-run",
        run_name="analysis",
        phase="train",
        completed_iteration_ids=(1, 2),
        consistency_eps=1e-8,
        consistency_by_dataset_iteration={(0, 1): [0.25, 0.75], (0, 2): [1.0]},
        window_sizes=(2,),
    )

    assert rows == [
        ("training-run", "analysis", "train", 1, 0, 2, 1, 1, 1, 2, 1.0, 0.5, 1e-8),
        ("training-run", "analysis", "train", 2, 0, 2, 2, 1, 2, 3, 2.0, 2.0 / 3, 1e-8),
    ]
    assert set(materializer.TABLE_COLUMNS) == {
        "training_scalar",
        "expert_load",
        "expert_load_summary",
        "router_entropy",
        "pathway_consistency",
    }
    assert not hasattr(metrics, "RapidLevenshtein")


def test_router_probability_reader_rejects_dataset_mismatch_across_layers() -> None:
    args = _args(
        raw_db="raw",
        raw_table="payload",
        expected_train_iters=1,
        expected_samples_per_iteration=1,
    )
    tensor = torch.tensor([0.8, 0.2], dtype=torch.float32)
    encoded = (b"torch.float", [2], tensor.numpy().tobytes())
    rows = [
        ("fwd", "train", 1, 0, 0, 0, 0, 0, 0, 0, 3, *encoded, 0, 16),
        ("fwd", "train", 1, 0, 0, 0, 1, 0, 0, 0, 4, *encoded, 0, 16),
    ]

    class FakeClient:
        def execute(self, _query, _params, settings=None):
            assert settings == {"strings_as_bytes": 1}
            return rows

    with pytest.raises(RuntimeError, match="inconsistent dataset IDs across layers"):
        materializer._read_router_probability_samples(FakeClient(), args, [1])


def test_pathways_join_iteration_to_latest_prior_weight_state(monkeypatch) -> None:
    args = _args()
    sample = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.float32)
    samples = {
        (0, 1): [((0, 0, 0, 0), sample), ((0, 1, 0, 0), sample.flip(-1))],
        (0, 2): [((0, 0, 0, 0), sample), ((0, 1, 0, 0), sample.flip(-1))],
    }
    requested_boundaries = []
    requested_states = []

    monkeypatch.setattr(
        materializer,
        "_read_router_probability_samples",
        lambda _client, _args, _accepted_ids: samples,
    )

    def fake_latest_state(_client, _args, *, before_iteration):
        requested_boundaries.append(before_iteration)
        return 0

    def fake_weights(_client, _args, *, state_id, accepted_attempts):
        assert accepted_attempts == {1: 0, 2: 0}
        requested_states.append(state_id)
        return {0: torch.eye(2), 1: torch.eye(2)}

    monkeypatch.setattr(
        materializer, "_latest_router_weight_state_id", fake_latest_state
    )
    monkeypatch.setattr(materializer, "_read_router_weight_state", fake_weights)

    consistency_rows = materializer._materialize_pathways(
        object(), args, {1: 0, 2: 0}
    )

    assert requested_boundaries == [1, 2]
    assert requested_states == [0, 0]
    assert len(consistency_rows) == 2
    assert all(row[9] == 2 for row in consistency_rows)


def test_materializer_refuses_raw_database_as_processed_database() -> None:
    with pytest.raises(ValueError, match="must be different"):
        materializer.main(
            [
                "--raw-db",
                "same_db",
                "--processed-db",
                "same_db",
                "--model-id",
                "model",
                "--run-name",
                "run",
                "--expected-train-iters",
                "1",
            ]
        )


def test_router_weight_consumer_merges_new_fragments_for_same_iteration(monkeypatch):
    from tests.test_weight_capture import make_case, materialize
    captures, expected = make_case(tp=2, fsdp=3, replicas=2, dtype=torch.float32)
    payload, topology = materialize(captures)
    args = _args(raw_db='raw_db',raw_table='raw',model_id='run',
                 expected_layer_count=1,expected_expert_count=5,expected_hidden_size=7)
    raw = [('iter','train',3,-1,-1,-1,0,r['producer_rank'],0,1,1,0,-1,
            'torch.uint8',list(r['value'].shape),r['value'].numpy().tobytes())
           for r in payload if r['act_name']=='router_projection_weight']
    def execute(client, query, parameters):
        if 'weight_layout_json' in query:
            return [(r['model_id'],r['producer_rank'],r['weight_layout_json']) for r in topology]
        return raw
    monkeypatch.setattr(materializer,'_raw_execute',execute)
    result=materializer._read_router_weight_state(None,args,state_id=3,accepted_attempts={3:1})
    torch.testing.assert_close(result[0],expected['router_projection_weight'])


def _entropy_row(sample, shard, start, end, value):
    return ("router_token_entropy_mean", "fwd", "train", 1, 0, 0, sample, 0, shard,
            start, end, 1, 0, 0, value)


def test_router_entropy_merges_tensor_parallel_shards_by_token_count() -> None:
    rows = [row for sample in (0, 1) for row in (
        _entropy_row(sample, 0, 0, 8, 0.5),
        _entropy_row(sample, 1, 8, 16, 1.5),
        _entropy_row(sample, 2, 16, 16, 9.0),  # A shard holding no tokens of the sample.
    )]
    result = materializer._materialize_router_entropy(rows, _args())
    assert result == [("training-run", "analysis", "train", 1, 1, 0, 1.0)]


def test_router_entropy_single_shard_rows_are_unchanged() -> None:
    rows = [_entropy_row(0, 0, 0, 16, 0.5), _entropy_row(1, 0, 0, 12, 1.5)]
    result = materializer._materialize_router_entropy(rows, _args())
    assert result == [("training-run", "analysis", "train", 1, 1, 0, 1.0)]


def _router_probs_client(rows):
    class FakeClient:
        def execute(self, _query, _params, settings=None):
            return rows
    return FakeClient()


def _probs_row(sample, layer, shard, start, end, probs):
    tensor = torch.tensor(probs, dtype=torch.float32)
    return ("fwd", "train", 1, 0, 0, sample, layer, shard, 0, 0, 3,
            b"torch.float", [2], tensor.numpy().tobytes(), start, end)


@pytest.mark.parametrize("tensor_parallel", [False, True])
def test_router_probability_reader_merges_tensor_parallel_shards(tensor_parallel) -> None:
    args = _args(raw_db="raw", raw_table="payload", expected_train_iters=1)
    rows = []
    for sample in (0, 1):
        for layer in (0, 1):
            if tensor_parallel:
                rows += [_probs_row(sample, layer, 0, 0, 8, [0.5, 0.5]),
                         _probs_row(sample, layer, 1, 8, 16, [0.9, 0.1]),
                         _probs_row(sample, layer, 2, 16, 16, [0.0, 1.0])]
            else:
                rows.append(_probs_row(sample, layer, 0, 0, 16, [0.7, 0.3]))
    result = materializer._read_router_probability_samples(_router_probs_client(rows), args, [1])
    samples = result[(3, 1)]
    assert [coordinate for coordinate, _ in samples] == [(0, 0, 0, 0), (0, 0, 1, 0)]
    for _, tensor in samples:
        torch.testing.assert_close(tensor, torch.tensor([[0.7, 0.3], [0.7, 0.3]]))
