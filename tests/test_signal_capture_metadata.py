"""CPU tests for scheduled-payload counts and lifecycle metadata publication."""
from types import SimpleNamespace
from dataclasses import replace
import pytest
import torch
from dmi.api.v1 import HookOutput, ProducerPlanEntry, TransportSpec, TransportType, OutputStorage, RecordType
from dmi_megatron_integration.records.format import MegatronRecordFormat
from dmi_megatron_integration.records.metadata import MegatronRecordMetadata
from dmi_megatron_integration.schedule_runtime import MegatronScheduleRuntime
from tests.test_megatron_schedule_runtime import FakePropagator


def record(fmt,phase,batch,attempt,counts=(2,0,3),name='hidden'):
    metadata=MegatronRecordMetadata('r',name,'fwd',phase,batch,0,0,0,0,0,valid_counts=counts,attempt_id=attempt)
    entry=ProducerPlanEntry.from_output(output_id=65536,output_spec=TransportSpec(name, transport_type=TransportType.SEQ_PREFIX_PACK,feature_bytes=8,output_shape=(-1,2)),output=HookOutput(torch.zeros(3,3,2)))
    return fmt.encode(metadata,entry)


def runtime_with_records():
    rows=[]
    runtime=MegatronScheduleRuntime(FakePropagator(),host_engine=SimpleNamespace(submit_record=lambda layout,row,types,**kwargs:rows.append((layout,row,types))))
    runtime.record_format=MegatronRecordFormat('raw',producer_rank=5)
    runtime.producer_rank=5
    runtime.adaptor=SimpleNamespace(model_id='r',begin_attempt=lambda **kw:None,end_attempt=lambda **kw:None,clear_current_event=lambda:None)
    return runtime,rows


def test_count_is_post_split_scheduled_rows_including_scalars_not_status():
    fmt=MegatronRecordFormat('raw',producer_rank=5)
    record(fmt,'train',0,0)  # Initial/resume snapshot excluded.
    fmt.count_records=True
    descriptor=record(fmt,'train',1,0)
    assert len(descriptor.rows)==2
    assert descriptor.rows[0][-2]==5
    meta=MegatronRecordMetadata('r','grad_norm','iter','train',1,-1,-1,-1,-1,0)
    spec=TransportSpec('grad_norm',storage=OutputStorage.SCALAR_FLOAT,record_type=RecordType.PER_ITERATION)
    entry=ProducerPlanEntry.from_output(output_id=65537,output_spec=spec,output=HookOutput(torch.zeros(1)))
    fmt.encode(meta,entry)
    fmt.encode(replace(meta,act_name='iteration_attempt_status'),entry)
    assert fmt.take_expected_count('train',1,0)==3
    assert fmt.take_expected_count('train',0,0)==0
    assert fmt.take_expected_count('train',1,0)==0


def test_training_retry_skipped_update_and_phase_total():
    runtime,rows=runtime_with_records()
    runtime.enter_phase('train',training_iteration_id_start=1)
    runtime.begin_logical_iteration(1)
    runtime.begin_attempt(0)
    record(runtime.record_format,'train',1,0)
    runtime.finish_attempt(0)
    runtime.begin_attempt(1)
    record(runtime.record_format,'train',1,1,counts=(1,0,0))
    runtime.finish_attempt(1,weights_updated=False)
    runtime.finish_logical_iteration()
    runtime.seal_current_phase()
    attempts=[row for layout,row,_ in rows if layout=='iteration_metadata']
    assert [(r[6],r[7],r[8],r[9]) for r in attempts]==[(0,0,0,2),(1,1,0,1)]
    assert all(r[5]==5 for r in attempts)
    end=[row for layout,row,_ in rows if layout=='phase_metadata' and row[5]=='exit'][0]
    assert end[6:]==(1,2,3)


def test_validation_each_batch_and_phase_metadata_include_zero_producer():
    runtime,rows=runtime_with_records()
    runtime.enter_phase('valid',training_iteration_id_start=600000,global_batch_id_start=101)
    runtime.begin_iteration(1,forward_only=True)
    record(runtime.record_format,'valid',101,0)
    runtime.end_iteration()
    runtime.begin_iteration(1,forward_only=True)
    runtime.end_iteration()
    runtime.seal_current_phase()
    attempts=[row for layout,row,_ in rows if layout=='iteration_metadata']
    assert [(r[2],r[3],r[4],r[6],r[7],r[8],r[9]) for r in attempts]==[(101,600000,0,0,1,0,2),(102,600000,0,0,1,0,0)]
    end=[row for layout,row,_ in rows if layout=='phase_metadata' and row[5]=='exit'][0]
    assert end[6:]==(101,103,2)


def test_graph_capture_does_not_count_dry_runs_and_restores_live_counting():
    runtime,rows=runtime_with_records()
    runtime.begin_logical_iteration(1)
    runtime.begin_attempt(0)
    runtime.begin_full_iteration_capture()
    record(runtime.record_format,'train',1,0)
    runtime.finish_full_iteration_capture()
    assert runtime.record_format.count_records
    record(runtime.record_format,'train',1,0)
    runtime.finish_attempt(1,weights_updated=True)
    meta=[row for layout,row,_ in rows if layout=='iteration_metadata'][0]
    assert meta[8:]==(1,2,1)


def test_incomplete_attempt_cannot_publish_phase_complete_marker():
    runtime,rows=runtime_with_records()
    runtime.enter_phase('train',training_iteration_id_start=1)
    runtime.begin_logical_iteration(1)
    runtime.begin_attempt(0)
    with pytest.raises(RuntimeError,match='unfinished attempt'):
        runtime.seal_current_phase()
    assert not any(layout=='phase_metadata' and row[5]=='exit' for layout,row,_ in rows)


def _eval_pass(runtime, phase, training, start, batches=1):
    runtime.enter_phase(phase, training_iteration_id_start=training,
                        training_iteration_id_end=training + 1, global_batch_id_start=start)
    for _ in range(batches):
        runtime.begin_iteration(1, forward_only=True)
        runtime.end_iteration()


def test_final_validation_after_last_in_loop_validation_is_a_separate_pass():
    runtime, rows = runtime_with_records()
    runtime.enter_phase('train', training_iteration_id_start=1)
    _eval_pass(runtime, 'valid', 4, 1, batches=2)   # in-loop at the last iteration
    _eval_pass(runtime, 'valid', 4, 3, batches=2)   # post-training validation
    _eval_pass(runtime, 'test', 4, 1)
    runtime.seal_current_phase()
    exits = [(r[1], r[2], r[3], r[6], r[7]) for layout, r, _ in rows
             if layout == 'phase_metadata' and r[5] == 'exit' and r[1] != 'train']
    assert exits == [('valid', 4, 0, 1, 3), ('valid', 4, 1, 3, 5), ('test', 4, 0, 1, 2)]


def test_validations_at_different_iterations_keep_index_zero():
    runtime, rows = runtime_with_records()
    for training, start in ((2, 1), (4, 2)):
        runtime.enter_phase('train', training_iteration_id_start=training - 1)
        _eval_pass(runtime, 'valid', training, start)
    runtime.seal_current_phase()
    exits = [(r[2], r[3]) for layout, r, _ in rows
             if layout == 'phase_metadata' and r[5] == 'exit' and r[1] == 'valid']
    assert exits == [(2, 0), (4, 0)]


def _train_segment(runtime, first, last):
    runtime.enter_phase('train', training_iteration_id_start=first, global_batch_id_start=first)
    for iteration in range(first, last + 1):
        runtime.begin_logical_iteration(iteration)
        runtime.begin_attempt(0)
        runtime.finish_attempt(1)
        runtime.finish_logical_iteration()


def test_train_phase_end_carries_the_last_iteration_of_the_segment():
    from dmi_megatron_integration.signals.events import Event, matches
    runtime, rows = runtime_with_records()
    _train_segment(runtime, 1, 2)
    _eval_pass(runtime, 'valid', 2, 1)
    _train_segment(runtime, 3, 4)
    _eval_pass(runtime, 'valid', 4, 2)
    runtime.seal_current_phase()
    exits = [(r[2], r[6], r[7]) for layout, r, _ in rows
             if layout == 'phase_metadata' and r[5] == 'exit' and r[1] == 'train']
    assert exits == [(2, 1, 3), (4, 3, 5)]
    events = [Event('r', 'phase_end', 'train', label) for label, _, _ in exits]
    assert all(matches({'event': 'phase_end', 'phase': 'train', 'every_n_iterations': 2}, e)
               for e in events)


def test_empty_train_segment_writes_no_train_exit_row():
    runtime, rows = runtime_with_records()
    _train_segment(runtime, 1, 2)
    _eval_pass(runtime, 'valid', 2, 1)
    # Exit at the evaluation iteration: train is re-entered, then the run closes.
    runtime.enter_phase('train', training_iteration_id_start=3, global_batch_id_start=3)
    runtime.seal_current_phase()
    exits = [(r[2], r[6], r[7]) for layout, r, _ in rows
             if layout == 'phase_metadata' and r[5] == 'exit' and r[1] == 'train']
    assert exits == [(2, 1, 3)]


def _first_steps(rows):
    return [(r[1], r[2], r[10]) for layout, r, _ in rows if layout == 'iteration_metadata']


def test_iteration_metadata_carries_the_first_train_step_of_the_process():
    runtime, rows = runtime_with_records()
    _eval_pass(runtime, 'valid', 1, 1)  # Evaluation before any train step.
    _train_segment(runtime, 1, 2)
    _eval_pass(runtime, 'valid', 2, 2)
    _train_segment(runtime, 3, 3)
    runtime.seal_current_phase()
    assert _first_steps(rows) == [('valid', 1, -1), ('train', 1, 1), ('train', 2, 1),
                                  ('valid', 2, 1), ('train', 3, 1)]
    meta = [r for layout, r, _ in rows if layout == 'iteration_metadata'][0]
    types = [t for layout, _, t in rows if layout == 'iteration_metadata'][0]
    assert len(meta) == len(types) == len(runtime.record_format.schema.layout('iteration_metadata').columns)
    assert types[-1] == 'int64'


def test_exact_resume_restarts_the_first_train_step_after_the_checkpoint():
    runtime, rows = runtime_with_records()
    _train_segment(runtime, 1, 2)
    state = runtime.exact_resume_state_dict(checkpoint_iteration=2)
    runtime.seal_current_phase()
    rows.clear()
    runtime.load_exact_resume_state_dict(state, checkpoint_iteration=2)
    _eval_pass(runtime, 'valid', 2, state['next_validation_global_batch_id'])
    _train_segment(runtime, 3, 4)
    runtime.seal_current_phase()
    assert _first_steps(rows) == [('valid', 1, -1), ('train', 3, 3), ('train', 4, 3)]


def test_non_exact_resume_starts_at_the_first_train_step_begun():
    runtime, rows = runtime_with_records()
    _train_segment(runtime, 5, 6)
    runtime.seal_current_phase()
    assert _first_steps(rows) == [('train', 5, 5), ('train', 6, 5)]


def test_skipped_step_publishes_metadata_and_extends_its_phase():
    runtime, rows = runtime_with_records()
    runtime.enter_phase('train', training_iteration_id_start=1, global_batch_id_start=1)
    runtime.skip_iteration(1)  # Skipped right after start: also the first step of the process.
    _train_segment_steps(runtime, 2, 2)
    runtime.skip_iteration(3)
    state = runtime.exact_resume_state_dict(checkpoint_iteration=3)  # A checkpoint after a skipped step.
    assert state['next_training_global_batch_id'] == 4
    runtime.seal_current_phase()
    attempts = [r for layout, r, _ in rows if layout == 'iteration_metadata']
    # (batch, attempt, status, weights_updated, expected rows, first step)
    assert [(r[2], r[6], r[7], r[8], r[9], r[10]) for r in attempts] == [
        (1, 0, 2, 0, 0, 1), (2, 0, 1, 0, 0, 1), (3, 0, 2, 0, 0, 1)]
    assert all(r[5] == 5 for r in attempts)
    exits = [(r[2], r[6], r[7], r[8]) for layout, r, _ in rows
             if layout == 'phase_metadata' and r[5] == 'exit']
    assert exits == [(3, 1, 4, 0)]


def _train_segment_steps(runtime, first, last):
    for iteration in range(first, last + 1):
        runtime.begin_logical_iteration(iteration)
        runtime.begin_attempt(0)
        runtime.finish_attempt(1)
        runtime.finish_logical_iteration()
