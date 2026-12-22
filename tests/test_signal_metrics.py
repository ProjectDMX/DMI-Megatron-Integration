"""Unit tests of the numerical metric transforms, on CPU with synthetic inputs."""

import itertools
import math

import numpy as np
import pytest
import torch

from dmi_megatron_integration.signals.definition import Row
from dmi_megatron_integration.signals.metrics import (
    cka, expert_output_cka, lid_and_pr, participation_ratio, pathway_distance,
    pathway_strings, qk_update_spectrum, twonn,
)
from dmi_megatron_integration.signals.metrics.common import seed_from_key
from dmi_megatron_integration.signals.metrics.dimension import pooled_samples, singleton_samples
from dmi_megatron_integration.signals.metrics.qk_spectrum import entropy, spectra


def sample(dataset_id, index, **values):
    return Row(model_id='r', phase='valid', global_batch_id=10 + index, attempt_id=0, dp_rank=0,
               microbatch_id=0, sample_index=0, dataset_id=dataset_id, **values)


# Pathway

def test_pathway_strings_keep_the_smallest_set_reaching_the_threshold():
    weights = np.array([[[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]]])
    paths, counts = pathway_strings(weights, 0.7)
    assert paths == ['0,1-2'] and counts.tolist() == [[2, 1]]
    # Ties keep the lower expert ID first (stable sort).
    assert pathway_strings(np.array([[[0.4, 0.4, 0.2]]]), 0.7)[0] == ['0,1']


def test_pathway_distance_is_the_mean_character_edit_distance_per_group():
    pytest.importorskip('rapidfuzz')

    def logits(*experts):
        x = torch.full((2, 4), -30.0)
        for e in experts:
            x[:, e] = 0.0
        return x
    # One layer per row: paths "0", "0,1" (sorted by weight, ties by ID), "2".
    rows = [sample(0, 0, layer_no=1, value=logits(0)), sample(0, 1, layer_no=1, value=logits(0, 1)),
            sample(1, 2, layer_no=1, value=logits(2))]
    result, = pathway_distance(rows, groups={'a': [0], 'ab': [0, 1], 'empty': [7]}, threshold=0.7)
    by = {r['group']: r for r in result}
    assert (by['a']['pathway_distance'], by['a']['pairs']) == (2.0, 1)
    assert by['ab']['pathway_distance'] == pytest.approx((2 + 1 + 3) / 3) and by['ab']['rows'] == 3
    assert by['empty']['pathway_distance'] is None and by['empty']['pairs'] == 0
    assert (by['a']['global_batch_id_start'], by['a']['global_batch_id_end']) == (10, 13)


def test_pathway_rejects_rows_with_different_layers():
    pytest.importorskip('rapidfuzz')
    rows = [sample(0, 0, layer_no=1, value=torch.zeros(1, 2)), sample(0, 1, layer_no=2, value=torch.zeros(1, 2))]
    with pytest.raises(ValueError, match='same layers'):
        pathway_distance(rows, groups={'a': [0]})


# LiD and participation ratio

def test_participation_ratio_identities():
    rng = np.random.default_rng(0)
    rank_one = np.outer(rng.standard_normal(50), rng.standard_normal(8))
    assert participation_ratio(rank_one) == pytest.approx(1.0)
    # Equal variance on k orthogonal directions gives k.
    basis = np.zeros((40, 6))
    for i in range(40):
        basis[i, i % 4] = 1.0 if i % 8 < 4 else -1.0
    assert participation_ratio(basis) == pytest.approx(4.0)


def test_twonn_recovers_the_dimension_of_a_flat_subspace():
    rng = np.random.default_rng(1)
    points = rng.standard_normal((1500, 3)) @ rng.standard_normal((3, 32))
    assert float(twonn(points, neighbors=64).mean()) == pytest.approx(3.0, rel=0.25)


def test_seed_and_singleton_sampling_follow_the_documented_rule():
    key = 'example:dataset'
    assert seed_from_key(key) == int.from_bytes(__import__('hashlib').sha256(key.encode()).digest()[:8], 'little')
    seed = seed_from_key(key)
    small, large = singleton_samples(5000, seed, lid_tokens=10000, lid_min_tokens=3000, pr_tokens=1024, pr_draw=3000)
    assert len(small) == 1024 and len(large) == 3000
    np.testing.assert_array_equal(small, np.random.default_rng(seed).choice(5000, 3000, replace=False)[:1024])
    np.testing.assert_array_equal(large, np.random.default_rng(seed).choice(5000, 3000, replace=False))
    small, large = singleton_samples(2000, seed)
    assert len(small) == 1024 and len(large) == 0
    with pytest.raises(ValueError, match='PR sample'):
        singleton_samples(1000, seed)


def test_pooled_sampling_splits_the_total_by_candidate_counts():
    reservoirs = [np.arange(100), np.arange(60), np.arange(80)]
    selections, pr = pooled_samples(reservoirs, [1000, 600, 800], 7, lid_tokens=150, pr_tokens=40)
    assert sum(len(s) for s in selections) == 150 and len(pr) == 40 and len(set(pr)) == 40
    assert all(len(set(s)) == len(s) <= len(r) for s, r in zip(selections, reservoirs))
    again, pr_again = pooled_samples(reservoirs, [1000, 600, 800], 7, lid_tokens=150, pr_tokens=40)
    assert all(np.array_equal(a, b) for a, b in zip(selections, again)) and np.array_equal(pr, pr_again)


def _hidden_rows(eos=9):
    rows, tokens = [], []
    for index in range(30):
        dataset = index % 2
        ids = torch.arange(40, dtype=torch.int32) % 10
        value = torch.randn(40, 6, generator=torch.Generator().manual_seed(index)).to(torch.bfloat16)
        rows.append(sample(dataset, index, value=value))
        tokens.append(sample(dataset, index, value=ids))
    return rows, tokens


def test_lid_and_pr_exclude_token_ids_and_pool_groups(tmp_path):
    rows, tokens = _hidden_rows()
    options = dict(lid_tokens=400, lid_min_tokens=300, pr_tokens=100, pr_draw=300, neighbors=16)
    groups = {'zero': [0], 'both': [0, 1]}
    result, = lid_and_pr(rows, tokens, groups=groups, seed_key='k', exclude_token_id=9, **options)
    by = {r['group']: r for r in result}
    # 15 rows x 36 non-excluded tokens = 540 candidates per dataset.
    assert by['zero']['lid_tokens'] == 400 and by['zero']['pr_tokens'] == 100
    assert by['both']['lid_tokens'] == 400 and by['both']['pr_tokens'] == 100
    assert all(math.isfinite(r['lid']) and math.isfinite(r['participation_ratio']) for r in result)
    # A one-dataset group samples with the "<seed_key>:dataset:<id>" seed.
    small, _ = singleton_samples(540, seed_from_key('k:dataset:0'), lid_tokens=400, lid_min_tokens=300,
                                 pr_tokens=100, pr_draw=300)
    points = [(i, p) for i in range(0, 30, 2) for p in range(40) if p % 10 != 9]
    x = torch.stack([rows[i].value[p] for i, p in (points[j] for j in small)]).float().numpy()
    assert by['zero']['participation_ratio'] == pytest.approx(participation_ratio(x))
    # Without exclusion there are 600 candidates, so the sample differs.
    plain, = lid_and_pr(rows, groups={'zero': [0]}, seed_key='k', **options)
    assert plain[0]['participation_ratio'] != by['zero']['participation_ratio']
    # Excluded positions are never sampled: make them outliers and compare.
    poisoned = [Row(r, value=torch.where((t.value == 9)[:, None], torch.tensor(1e4), r.value.float()).to(torch.bfloat16))
                for r, t in zip(rows, tokens)]
    again, = lid_and_pr(poisoned, tokens, groups=groups, seed_key='k', exclude_token_id=9, **options)
    assert again == result
    # Groups can come from a YAML file.
    path = tmp_path / 'groups.yaml'
    path.write_text('groups:\n  zero: [0]\n  both: [0, 1]\n')
    from_file, = lid_and_pr(rows, tokens, groups=str(path), seed_key='k', exclude_token_id=9, **options)
    assert from_file == result
    with pytest.raises(ValueError, match='input_token_ids'):
        lid_and_pr(rows, groups=groups, seed_key='k', exclude_token_id=9, **options)


# Q/K update spectrum

def test_entropy_and_effective_rank_on_hand_cases():
    assert entropy(torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64), 4) == pytest.approx(math.log(4))
    assert entropy(torch.tensor([2.0, 0.0], dtype=torch.float64), 2) == pytest.approx(0.0)
    assert math.isnan(entropy(torch.zeros(3, dtype=torch.float64), 3))


def _qk(heads, groups, head_dim=4, hidden=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(heads * head_dim, hidden, generator=g, dtype=torch.float64),
            torch.randn(groups * head_dim, hidden, generator=g, dtype=torch.float64))


def test_compressed_core_matches_the_full_bilinear_svd():
    q0, k0 = _qk(2, 2)
    q1, k1 = q0 + 0.01 * _qk(2, 2, seed=1)[0], k0 + 0.01 * _qk(2, 2, seed=2)[1]
    values = spectra(q0, k0, q1, k1, heads=2)
    for h in range(2):
        rows = slice(4 * h, 4 * h + 4)
        full = (q1[rows] - q0[rows]).T @ k0[rows] + q0[rows].T @ (k1[rows] - k0[rows])
        assert values[h] == pytest.approx(entropy(torch.linalg.svdvals(full), 16), rel=1e-10)


def test_grouped_query_attention_equals_expanded_keys():
    q0, k0 = _qk(4, 2)
    q1, k1 = q0 + 0.01 * _qk(4, 2, seed=1)[0], k0 + 0.01 * _qk(4, 2, seed=2)[1]
    expand = lambda k: k.reshape(2, 4, -1).repeat_interleave(2, dim=0).reshape(16, -1)
    assert spectra(q0, k0, q1, k1, heads=4) == pytest.approx(spectra(q0, expand(k0), q1, expand(k1), heads=4))


def _weight_rows(q, k, layer, batch=5):
    base = dict(model_id='r', phase='train', global_batch_id=batch, attempt_id=0, layer_no=layer)
    return [Row(base, act_name='query_projection_weight', value=q), Row(base, act_name='key_projection_weight', value=k)]


def test_rank_one_query_bias_lowers_effective_rank_only_in_its_layer():
    previous, current = [], []
    for layer in range(2):
        q0, k0 = _qk(2, 2, seed=10 + layer)
        dq, dk = _qk(2, 2, seed=20 + layer)
        q1, k1 = q0 + 0.01 * dq, k0 + 0.01 * dk
        if layer == 1:
            q1 = q1 + 5.0 * torch.outer(torch.ones(8, dtype=torch.float64), torch.ones(16, dtype=torch.float64))
        previous += _weight_rows(q0, k0, layer, 4)
        current += _weight_rows(q1, k1, layer, 5)
        healthy = _weight_rows(q0 + 0.01 * dq, k1, layer, 5)
    result, = qk_update_spectrum(current, previous, num_attention_heads=2)
    by = {r['layer_no']: r for r in result}
    reference, = qk_update_spectrum(current[:2] + healthy, previous, num_attention_heads=2)
    ref = {r['layer_no']: r for r in reference}
    assert by[0] == ref[0]
    assert by[1]['effective_rank'] < ref[1]['effective_rank']
    assert by[1]['global_batch_id'] == 5


def test_qk_without_previous_snapshot_or_update():
    q, k = _qk(2, 2)
    assert qk_update_spectrum(_weight_rows(q, k, 0), [], num_attention_heads=2) == ([],)
    result, = qk_update_spectrum(_weight_rows(q, k, 0), _weight_rows(q, k, 0, 4), num_attention_heads=2)
    assert math.isnan(result[0]['entropy']) and math.isnan(result[0]['effective_rank'])


# CKA

def test_cka_gram_form_identities():
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(20, 5, generator=g), torch.randn(20, 7, generator=g)
    xc, yc = (x.double() - x.double().mean(0)), (y.double() - y.double().mean(0))
    feature = (xc.T @ yc).square().sum() / ((xc.T @ xc).square().sum().sqrt() * (yc.T @ yc).square().sum().sqrt())
    assert cka(x, y) == pytest.approx(float(feature), rel=1e-12)
    assert cka(x, x) == pytest.approx(1.0)
    rotation, _ = torch.linalg.qr(torch.randn(5, 5, generator=g))
    assert cka(x, 3.0 * x @ rotation) == pytest.approx(1.0)
    assert cka(x[:2], y[:2]) is None


def test_expert_output_cka_unweights_and_intersects_tokens():
    from tests.test_signal_reconstruction import fixture
    from dmi_megatron_integration.materialization.reconstruction import reconstruct_expert_outputs
    rows, weight_rows, topology, truth, _, pairs = fixture()
    experts, = reconstruct_expert_outputs(rows, topology)
    result, = expert_output_cka(experts, weight_rows)
    assert {(r['expert_a'], r['expert_b']) for r in result} == set(pairs)
    ids = rows[0].value
    for r in result:
        mask = (ids[:, 0] == r['expert_a']) & (ids[:, 1] == r['expert_b'])
        expected = cka(torch.cat([x[mask, 0] for x in truth]), torch.cat([x[mask, 1] for x in truth]))
        assert r['tokens'] == int(mask.sum()) * 2 and r['cka'] == pytest.approx(expected, abs=1e-12)
    chosen, = expert_output_cka(experts, weight_rows, expert_pairs=[[0, 1]])
    assert [(r['expert_a'], r['expert_b']) for r in chosen] == [(0, 1)]
    with pytest.raises(ValueError, match='No routing weights'):
        expert_output_cka(experts, weight_rows[:1])


# Worker end to end with the example configuration

from tests.test_signals import capture_tables, storage  # noqa: E402,F401  CPU ClickHouse fixture


def _tensor_row(coords, act, batch, dataset, value, *, layer=-1, shard=0, start=0, end=None):
    row = {n: 0 for n, _ in coords}
    raw = value.view(torch.int16) if value.dtype is torch.bfloat16 else value
    row.update(model_id='r', act_name=act, phase='valid', direction='fwd', global_batch_id=batch,
               dataset_id=dataset, layer_no=layer, shard_rank=shard, producer_rank=shard,
               token_start=start, token_end=value.shape[0] + start if end is None else end,
               dtype=str(value.dtype), shape=list(value.shape), bytes=raw.numpy().tobytes())
    return row


def test_example_quality_signals_run_in_the_worker(storage):
    from pathlib import Path
    import yaml
    from dmi_megatron_integration.materialization.reconstruction import merge_token_shards
    from dmi_megatron_integration.signals import SignalWorker, parse_config
    from dmi_megatron_integration.signals.events import Event
    coords = capture_tables(storage)
    tensor_columns = coords + [('dtype', 'String'), ('shape', 'Array(Int64)'), ('bytes', 'String')]
    rows = []
    for batch in range(1, 17):
        dataset = batch % 2
        g = torch.Generator().manual_seed(batch)
        hidden = torch.randn(40, 8, generator=g).to(torch.bfloat16)
        rows += [_tensor_row(coords, 'hook_resid_final', batch, dataset, hidden[:20], shard=0, start=0),
                 _tensor_row(coords, 'hook_resid_final', batch, dataset, hidden[20:], shard=1, start=20)]
        rows.append(_tensor_row(coords, 'input_token_ids', batch, dataset, (torch.arange(40) % 10).to(torch.int32)))
        for layer in range(2):
            rows.append(_tensor_row(coords, 'router_logits', batch, dataset, torch.randn(40, 4, generator=g), layer=layer))
    storage._insert('raw', rows, tensor_columns)
    meta = storage.schema('raw_iteration_metadata')
    storage._insert('raw_iteration_metadata', [dict(zip([n for n, _ in meta], ('r', 'valid', b, 5, 0, 0, 0, 1, 0, 1, 1)))
                                               for b in range(1, 17)], meta)
    document = yaml.safe_load((Path(__file__).parents[1] / 'examples/signals/quality.yaml').read_text())
    groups = {'a': [0], 'ab': [0, 1]}
    options = dict(lid_tokens=200, lid_min_tokens=100, pr_tokens=50, pr_draw=100, neighbors=16)
    for signal in document['signals']:
        for query in signal['inputs']:
            if query['from'].get('table') == 'dmi_training_tensors':
                query['from']['table'] = 'raw'
        if 'params' in signal:
            signal['params']['groups'] = groups
        if signal['name'] == 'lid_pr':
            signal['params'].update(options, exclude_token_id=9)
    event = Event('r', 'validation_end', 'valid', 5, start=1, end=17)
    worker = SignalWorker(parse_config(document), storage)
    lid = worker.execute('lid_pr', event)[0]
    pathway = worker.execute('pathway', event)[0]

    from dmi_megatron_integration.signals.storage import decode_rows
    names = [n for n, _ in tensor_columns]
    decoded = decode_rows([[r[n] for n in names] for r in rows], tensor_columns)
    merged, = merge_token_shards([r for r in decoded if r.act_name in ('hook_resid_final', 'router_logits')])
    tokens = [r for r in decoded if r.act_name == 'input_token_ids']
    expected_lid, = lid_and_pr([r for r in merged if r.act_name == 'hook_resid_final'], tokens, groups=groups,
                               seed_key='example', exclude_token_id=9, **options)
    expected_pathway, = pathway_distance([r for r in merged if r.act_name == 'router_logits'], groups=groups)
    assert [dict(r) for r in lid] == expected_lid
    assert [dict(r) for r in pathway] == expected_pathway
    assert {r['group'] for r in lid} == {'a', 'ab'} and all(r['pairs'] > 0 for r in pathway)
