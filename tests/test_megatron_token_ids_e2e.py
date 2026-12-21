"""Actual ring/storage coverage for the per-sample input token-id hook."""

from __future__ import annotations

import os
import uuid

import pytest
import torch

from tests import test_megatron_real_training_e2e as e2e

SEQ_LENGTH = 16


def _expected_tokens(valid_count: int) -> torch.Tensor:
    # Document d of the varying-valid-count dataset holds SEQ_LENGTH - d real tokens.
    document = SEQ_LENGTH - valid_count
    return ((torch.arange(valid_count) + document) % 120 + 1).to(torch.int32)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Megatron token-id E2E needs CUDA")
@pytest.mark.parametrize(
    "tp,dp,pp",
    [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
    ids=["standalone", "tp2_sp", "dp2", "pp2"],
)
def test_input_token_ids_match_data_and_resid_final_rows(tmp_path, tp, dp, pp):
    nproc = tp * dp * pp
    if e2e._available_cuda_devices() < nproc:
        pytest.skip(f"requires {nproc} CUDA devices")
    client = e2e._clickhouse_client_or_skip()
    database = os.environ.get("DMX_DB_DATABASE", "default")
    table = f"dmi_token_ids_{uuid.uuid4().hex}"
    model_id = table
    batch = 2 * dp
    train_iters, eval_iters = 2, 1
    expected = {"train": train_iters * batch, "valid": eval_iters * batch}
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{e2e.ROOT}:{e2e.MEGATRON_ROOT}:{env.get('PYTHONPATH', '')}"
    env["DMI_ENABLE"] = "1"
    env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    if "DMI_REAL_E2E_CUDA_VISIBLE_DEVICES" in env:
        env["CUDA_VISIBLE_DEVICES"] = env["DMI_REAL_E2E_CUDA_VISIBLE_DEVICES"]
    cmd = e2e._tiny_megatron_router_summary_cmd(
        # The default interval runs only the final validation, once.
        model_id=model_id, train_iters=train_iters, eval_iters=eval_iters,
        micro_batch_size=1, global_batch_size=batch,
        nproc_per_node=nproc, tp_size=tp, pp_size=pp, ep_size=1,
        moe_token_dispatcher_type="allgather",
        transformer_impl="transformer_engine" if nproc > 1 else "local",
        database=database, table=table,
        extra_args=[
            "--dmi-hook-selection", "token-ids,resid_final",
            "--expert-tensor-parallel-size", "1", "--attention-backend", "unfused",
            *(["--sequence-parallel"] if tp > 1 else []),
        ],
    )
    data_prefix = tmp_path / "varying_valid_counts"
    e2e._build_varying_valid_count_indexed_gpt_dataset(data_prefix, seq_length=SEQ_LENGTH)
    cmd.remove("--mock-data")
    cmd += ["--data-path", str(data_prefix), "--split", "50,50,0"]
    try:
        client.execute(f"CREATE DATABASE IF NOT EXISTS `{database}`")
        e2e._create_training_table(client, database=database, table=table)
        e2e._run_megatron_cmd(cmd, env=env, log_path=tmp_path / "token_ids.log")
        e2e._wait_for_exact_act_rows(
            client, database=database, table=table, model_id=model_id,
            expected=sum(expected.values()), act_name="input_token_ids",
        )
        for phase, count in expected.items():
            rows = e2e._read_training_act_rows(
                database=database, table=table, model_id=model_id,
                act_name="input_token_ids", phase=phase,
            )
            assert len(rows) == len(dict(rows)) == count
            assert {key[5] for key, _ in rows} == set(range(dp))
            resid = e2e._read_training_act_rows(
                database=database, table=table, model_id=model_id,
                act_name="hook_resid_final", phase=phase,
            )
            intervals = {}
            for key, value in resid:
                intervals.setdefault(key[2:8], []).append((key[10], key[11]))
            valid_counts = set()
            for key, value in rows:
                # One replicated row per sample: shard 0, [0, valid_count).
                assert key[8] == -1 and key[9] == 0 and key[10] == 0
                valid_count = key[11]
                valid_counts.add(valid_count)
                assert value.dtype is torch.int32 and tuple(value.shape) == (valid_count,)
                assert torch.equal(value, _expected_tokens(valid_count))
                # The final residual rows of the same sample cover the same tokens.
                covered = sorted(intervals.pop(key[2:8]))
                assert covered[0][0] == 0 and covered[-1][1] == valid_count
                assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))
            assert not intervals
            assert len(valid_counts) > 1
    finally:
        for suffix in ("", "_scalar_float", "_scalar_int", "_eval_phase_boundary"):
            client.execute(f"DROP TABLE IF EXISTS `{database}`.`{table}{suffix}`")
        client.disconnect()
