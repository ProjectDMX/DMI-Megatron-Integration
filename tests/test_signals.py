"""Signal contract tests; optional real ClickHouse tests run on CPU only."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import uuid

import pytest

from dmi_megatron_integration.signals import parse_config, SignalWorker, Row
from dmi_megatron_integration.signals.definition import Output
from dmi_megatron_integration.signals.events import Event, EventPoller, readiness_query, matches
from dmi_megatron_integration.signals.storage import ClickHouseStorage

CALLS = []

def identity(rows):
    CALLS.append('identity')
    return (rows,)

def selected(rows):
    CALLS.append('selected')
    return ([{'id':row.id, 'score':row.value * 2} for row in rows],)

def merged(left, right):
    CALLS.append(('merged', len(left), len(right)))
    return ([{'id':row.id,'score':row.score + right[0].offset} for row in left], [{'n':len(left)}])


def declaration(name='root', event='validation_end', source=None, transform='identity', outputs=None):
    return dict(name=name, trigger={'event':event}, inputs=[{'from':source or {'table':'data'}, 'select':['*']}], transform=f'tests.test_signals:{transform}', output=outputs or [{'table':'result', 'columns':[{'name':'id','type':'Int64'},{'name':'value','type':'Float64'}]}])


def test_forward_reference_and_distinct_namespaces():
    producer=declaration('producer','on_demand',outputs=[{'signal':'same','columns':[{'name':'id','type':'Int64'},{'name':'value','type':'Float64'}]}])
    root=declaration(source={'table':'same'})
    root['inputs'][0]['joins']=[{'type':'inner','from':{'signal':'same','as':'v'},'on':[{'left':'same.id','op':'=','right':'v.id'}]}]
    registry=parse_config({'signals':[root,producer]})
    assert registry.outputs['same'][0].name=='producer'


@pytest.mark.parametrize('join', [False, True])
@pytest.mark.parametrize('event', ['iteration_end','validation_end','phase_end'])
def test_reject_non_on_demand_sources_at_parse(join,event):
    producer=declaration('producer',event,outputs=[{'signal':'v','columns':[{'name':'id','type':'Int64'}]}])
    root=declaration(source={'signal':'v'} if not join else None)
    if join:
        root['inputs'][0]['joins']=[{'type':'inner','from':{'signal':'v'},'on':[{'left':'data.id','op':'=','right':'v.id'}]}]
    with pytest.raises(ValueError,match=f'root.*v.*producer.*{event}'):
        parse_config({'signals':[root,producer]})


@pytest.mark.parametrize('source', [{'hook':'router_logits'}, {'table':'a','signal':'b'}, {'signal':'missing'}])
def test_invalid_sources(source):
    with pytest.raises(ValueError):
        parse_config({'signals':[declaration(source=source)]})


def test_cycles_and_root_cache_rejected():
    a=declaration('a','on_demand',{'signal':'v'},outputs=[{'signal':'v','columns':[{'name':'id','type':'Int64'}]}])
    with pytest.raises(ValueError,match='cycle'):
        parse_config({'signals':[a]})
    a=declaration();a['cache']={'mode':'once'}
    with pytest.raises(ValueError,match='on_demand'):
        parse_config({'signals':[a]})


def test_inclusive_trigger_and_on_demand_is_not_root():
    event=Event('run','validation_end','valid',600000)
    assert matches({'event':'validation_end','training_iteration_min':600000},event)
    assert not matches({'event':'validation_end','training_iteration_min':600001},event)
    assert not matches({'event':'on_demand'},event)
    registry=parse_config({'signals':[declaration('d','on_demand')]})
    with pytest.raises(ValueError,match='cannot be a root'):
        SignalWorker(registry,None).execute('d',event)


def test_config_import_has_no_training_or_gpu_initialization():
    code='import sys; import dmi_megatron_integration.signals; assert "torch" not in sys.modules; assert "megatron" not in sys.modules'
    subprocess.run([sys.executable,'-c',code],check=True)


@pytest.fixture
def storage():
    if os.environ.get('DMI_TEST_CLICKHOUSE')!='1':
        pytest.skip('Set DMI_TEST_CLICKHOUSE=1 for CPU ClickHouse integration tests')
    from clickhouse_driver import Client
    client=Client('localhost')
    database='dmi_signals_test_'+uuid.uuid4().hex
    client.execute('CREATE DATABASE '+database)
    s=ClickHouseStorage(client,database=database,base_table='raw',num_layers=4)
    try:
        yield s
    finally:
        client.execute('DROP DATABASE '+database+' SYNC')
        client.disconnect()


def seed(storage,name,columns,rows):
    storage.write(Output('table',name,tuple(columns)),rows)


def test_real_queries_virtual_joins_multiple_arguments_outputs_and_reuse(storage):
    CALLS.clear()
    seed(storage,'data',[('id','Int64'),('value','Float64')],[{'id':1,'value':2.0},{'id':2,'value':3.0}])
    seed(storage,'offsets',[('offset','Float64')],[{'offset':10.0}])
    producer=declaration('p','on_demand',transform='selected',outputs=[{'signal':'data','columns':[{'name':'id','type':'Int64'},{'name':'score','type':'Float64'}]}])
    root=declaration(transform='merged',outputs=[{'table':'result','columns':[{'name':'id','type':'Int64'},{'name':'score','type':'Float64'}]},{'signal':'summary','columns':[{'name':'n','type':'Int64'}]}])
    root['inputs']=[{'from':{'table':'data','as':'a'},'joins':[{'type':'inner','from':{'signal':'data','as':'b'},'on':[{'left':'a.id','op':'=','right':'b.id'}]}],'select':[{'column':'a.id','as':'id'},{'column':'b.score','as':'score'}]}, {'from':{'table':'offsets'},'select':['*']}]
    worker=SignalWorker(parse_config({'signals':[root,producer]}),storage)
    results=worker.execute('root',Event('run','validation_end','valid',10))
    assert sorted(results[0],key=lambda row:row.id)==[{'id':1,'score':14.0},{'id':2,'score':16.0}]
    assert results[1]==[{'n':2}]
    assert CALLS==['selected',('merged',2,1)]
    assert storage.client.execute('SELECT count() FROM '+storage.table('result'))==[(2,)]
    assert storage.client.execute('EXISTS TABLE '+storage.table('summary'))==[(0,)]


def test_once_cache_survives_worker_restart_and_empty_results(storage):
    CALLS.clear()
    seed(storage,'data',[('id','Int64'),('value','Float64')],[])
    producer=declaration('p','on_demand',outputs=[{'signal':'v','columns':[{'name':'id','type':'Int64'},{'name':'value','type':'Float64'}]}]);producer['cache']={'mode':'once'}
    root=declaration(source={'signal':'v'})
    registry=parse_config({'signals':[root,producer]})
    e=Event('run','validation_end','valid',600000)
    SignalWorker(registry,storage).execute('root',e)
    seed(storage,'data',[('id','Int64'),('value','Float64')],[{'id':1,'value':9.0}])
    assert SignalWorker(registry,storage).execute('root',Event('run','validation_end','valid',700000))==( [], )
    assert CALLS==['identity','identity','identity']  # Producer once, root twice.
    assert [c[0] for c in storage.schema('v_cache_once')]==['run_id','signal_name','id','value']
    assert SignalWorker(registry,storage).execute('root',Event('other-run','validation_end','valid',700000))[0][0].value==9.0


def test_tensor_roundtrip_and_layers_cutoff(storage):
    import torch
    seed(storage,'history',[('run_id','String'),('layer_no','Int32'),('training_iteration_id','Int64'),('x','Tensor')],
         [dict(run_id='r',layer_no=3,training_iteration_id=i,x=torch.tensor([[i]],dtype=torch.bfloat16)) for i in (5,6,7)])
    rows=storage.read({'from':{'table':'history'},'select':['*'],'scope':{'layers':[-1],'training_iteration':{'through':6}}},Event('r','validation_end','valid',8),{})
    assert sorted(r.training_iteration_id for r in rows)==[5,6]
    assert rows[0].x.dtype is torch.bfloat16
    assert sorted(r.x.item() for r in rows)==[5,6]


def capture_tables(storage):
    from dmi_megatron_integration.records.schema import TRAINING_ROW_COORDINATE_COLUMN_NAMES
    strings={'model_id','act_name','direction','phase'}
    coords=[(n,'String' if n in strings else 'Int64') for n in TRAINING_ROW_COORDINATE_COLUMN_NAMES]+[('producer_rank','Int32')]
    for suffix,values in [('',[('dtype','String'),('shape','Array(Int64)'),('bytes','String')]),('_scalar_float',[('value','Float64')]),('_scalar_int',[('value','Int64')])]:
        storage.create('raw'+suffix,coords+values)
    storage.create('raw_iteration_metadata',[('model_id','String'),('phase','String'),('global_batch_id','Int64'),('training_iteration_id','Int64'),('eval_index','Int32'),('producer_rank','Int32'),('attempt_id','Int32'),('status','Int32'),('weights_updated','Int32'),('expected_tensor_count','Int64'),('process_first_training_iteration_id','Int64')])
    storage.create('raw_phase_metadata',[('model_id','String'),('phase','String'),('training_iteration_id','Int64'),('eval_index','Int32'),('producer_rank','Int32'),('boundary_type','String'),('global_batch_id_start','Int64'),('global_batch_id_end','Int64'),('expected_tensor_count','Int64')])
    return coords


def payload(storage,coords,rank,attempt,batch=1,phase='train',invocation=0,data=b'\x00\x00\x00\x00',model='r'):
    row={n:0 for n,_ in coords}
    row.update(model_id=model,act_name='x',phase=phase,direction='fwd',global_batch_id=batch,producer_rank=rank,attempt_id=attempt,invocation_id=invocation,dtype='torch.float32',shape=[1],bytes=data)
    storage._insert('raw',[row],coords+[('dtype','String'),('shape','Array(Int64)'),('bytes','String')])


def iteration_meta(storage,rank,attempt,count,status=1,batch=1,phase='train',first=1):
    columns=storage.schema('raw_iteration_metadata')
    values=('r',phase,batch,600000,0,rank,attempt,status,0,count,first)
    storage._insert('raw_iteration_metadata',[dict(zip([n for n,_ in columns],values))],columns)


def test_iteration_readiness_counts_only_advancing_attempt_and_deduplicates_delivery(storage):
    coords=capture_tables(storage)
    e=Event('r','iteration_end','train',600000,1)
    poll=EventPoller(storage,run_id='r',expected_ranks=[0,1])
    iteration_meta(storage,0,0,1,status=0);payload(storage,coords,0,0)
    iteration_meta(storage,0,1,1);iteration_meta(storage,1,1,1)
    payload(storage,coords,0,1);payload(storage,coords,0,1)
    assert poll.ready(e) is None
    payload(storage,coords,1,1)
    assert poll.ready(e).attempt_id==1
    iteration_meta(storage,0,1,1)  # Duplicate metadata is harmless.
    assert poll.ready(e) is not None
    payload(storage,coords,1,1,invocation=1)  # Excess count is not ready.
    assert poll.ready(e) is None


def test_missing_zero_rank_metadata_and_disagreement(storage):
    capture_tables(storage)
    poll=EventPoller(storage,run_id='r',expected_ranks=[0,1])
    e=Event('r','iteration_end','valid',600000,1)
    iteration_meta(storage,0,0,0,phase='valid')
    assert poll.ready(e) is None
    iteration_meta(storage,1,0,0,phase='valid')
    assert poll.ready(e) is not None
    iteration_meta(storage,0,0,1,phase='valid')
    assert poll.ready(e) is None


def test_phase_waits_for_failed_attempts_and_late_earlier_batches(storage):
    coords=capture_tables(storage)
    columns=storage.schema('raw_phase_metadata')
    for rank in (0,1):
        row=dict(zip([n for n,_ in columns],('r','valid',600000,0,rank,'exit',1,3,3)))
        storage._insert('raw_phase_metadata',[row,row],columns)
        payload(storage,coords,rank,0,batch=2,phase='valid')
        payload(storage,coords,rank,1,batch=1,phase='valid')
        for attempt,status,batch in [(0,0,1),(1,1,1),(0,1,2)]:
            iteration_meta(storage,rank,attempt,1,status=status,batch=batch,phase='valid')
    poll=EventPoller(storage,run_id='r',expected_ranks=[0,1]);e=Event('r','validation_end','valid',600000)
    assert poll.ready(e) is None
    payload(storage,coords,0,0,batch=1,phase='valid')
    assert poll.ready(e) is None
    payload(storage,coords,1,0,batch=1,phase='valid')
    assert poll.ready(e).end==3


def test_capture_history_cutoff_uses_training_iteration_not_validation_batch(storage):
    coords=capture_tables(storage)
    for batch, training in [(101,5),(102,6),(103,7)]:
        payload(storage,coords,0,0,batch=batch,phase='valid')
        columns=storage.schema('raw_iteration_metadata')
        values=('r','valid',batch,training,0,0,0,1,0,1,1)
        storage._insert('raw_iteration_metadata',[dict(zip([n for n,_ in columns],values))],columns)
    result=storage.read({'from':{'table':'raw'},'select':['*'],'scope':{'phase':'valid','training_iteration':{'through':6}}},Event('r','validation_end','valid',9),{})
    assert sorted(r.global_batch_id for r in result)==[101,102]


def test_multiple_virtual_uses_compute_producer_once(storage):
    CALLS.clear()
    seed(storage,'data',[('id','Int64'),('value','Float64')],[{'id':1,'value':2.0}])
    producer=declaration('p','on_demand',outputs=[{'signal':'v','columns':[{'name':'id','type':'Int64'},{'name':'value','type':'Float64'}]}])
    root=declaration(source={'signal':'v','as':'a'})
    root['inputs'][0].update(joins=[{'type':'inner','from':{'signal':'v','as':'b'},'on':[{'left':'a.id','op':'=','right':'b.id'}]}],select=[{'column':'a.id','as':'id'},{'column':'b.value','as':'value'}])
    SignalWorker(parse_config({'signals':[root,producer]}),storage).execute('root',Event('r','validation_end','valid',1))
    assert CALLS==['identity','identity']


def test_production_metadata_schema_matches_clickhouse_readiness(storage):
    from dmi_megatron_integration.records.schema import build_training_schema
    schema=build_training_schema('raw')
    for layout in schema.layouts:
        columns=[]
        for col in layout.columns:
            kind=col.type.value
            if kind=='tensor':
                columns.extend([(col.dtype_column,'String'),(col.shape_column,'Array(Int64)'),(col.bytes_column,'String')])
            else:
                columns.append((col.name,{'string':'String','int64':'Int64','int32':'Int32','float64':'Float64'}[kind]))
        storage.create(layout.table,columns)
    poller=EventPoller(storage,run_id='r',expected_ranks=[0])
    assert poller.ready(Event('r','iteration_end','train',1,1)) is None


def test_cache_keeps_full_output_before_consumer_selection(storage):
    CALLS.clear()
    seed(storage,'data',[('id','Int64'),('value','Float64')],[{'id':1,'value':2.0},{'id':2,'value':3.0}])
    producer=declaration('p','on_demand',outputs=[{'signal':'v','columns':[{'name':'id','type':'Int64'},{'name':'value','type':'Float64'}]}]);producer['cache']={'mode':'once'}
    one=declaration('one',source={'signal':'v'});one['inputs'][0]['where']={'id':1}
    two=declaration('two',source={'signal':'v'});two['inputs'][0]['where']={'id':2}
    registry=parse_config({'signals':[one,two,producer]})
    event=Event('r','validation_end','valid',1)
    assert SignalWorker(registry,storage).execute('one',event)[0][0].id==1
    assert SignalWorker(registry,storage).execute('two',event)[0][0].id==2
    assert CALLS==['identity','identity','identity']


def test_native_sink_metadata_to_worker_readiness(storage):
    import torch
    from dmi.api.v1 import ClickHouseClientConfig, DMXHostEngine, StageConfig
    from dmi_megatron_integration.records.schema import build_training_schema
    schema=build_training_schema('raw')
    config=ClickHouseClientConfig();config.host='localhost';config.database=storage.database
    engine=DMXHostEngine(StageConfig.clickhouse_records(config,schema,parallelism=2))
    try:
        engine.start()
        assert engine.wait_until_ready(10.0)
        engine.submit_record('iteration_metadata',('r','train',1,1,0,0,0,1,1,1,1),('string','string','int64','int64','int32','int32','int32','int32','int32','int64','int64'),nbytes=64)
        assert engine.flush_and_wait(10.0)
        poller=EventPoller(storage,run_id='r',expected_ranks=[0])
        event=Event('r','iteration_end','train',1,1)
        assert poller.ready(event) is None
        cells=('r','x','fwd','train',1,0,0,0,0,0,0,1,0,0,0,0,torch.ones(1))
        types=tuple(c.type.value for c in schema.layout('tensor').columns)
        engine.submit_record('tensor',cells,types,nbytes=4)
        assert engine.flush_and_wait(10.0)
        assert poller.ready(event) is not None
    finally:
        assert engine.stop(True,10.0)


def test_worker_polls_readiness_before_root_and_does_not_relaunch(storage):
    CALLS.clear()
    coords=capture_tables(storage)
    seed(storage,'data',[('id','Int64'),('value','Float64')],[{'id':1,'value':2.0}])
    root=declaration(event='iteration_end')
    root['trigger']['phase']='train'
    worker=SignalWorker(parse_config({'signals':[root]}),storage)
    poller=EventPoller(storage,run_id='r',expected_ranks=[0])
    iteration_meta(storage,0,0,1)
    assert worker.poll_once(poller)==[]
    assert CALLS==[]
    payload(storage,coords,0,0)
    assert len(worker.poll_once(poller))==1
    assert CALLS==['identity']
    assert worker.poll_once(poller)==[]


def test_select_logical_tensor_column_and_alias(storage):
    import torch
    seed(storage,'t',[('x','Tensor')],[{'x':torch.arange(3)}])
    rows=storage.read({'from':{'table':'t'},'select':[{'column':'x','as':'hidden'}]},Event('r','validation_end','valid',1),{})
    assert set(rows[0])=={'hidden'}
    torch.testing.assert_close(rows[0].hidden,torch.arange(3))


def test_final_validation_after_last_in_loop_validation_is_its_own_event(storage):
    from types import SimpleNamespace
    from dmi_megatron_integration.records.format import MegatronRecordFormat
    from dmi_megatron_integration.schedule_runtime import MegatronScheduleRuntime
    from tests.test_megatron_schedule_runtime import FakePropagator
    capture_tables(storage)

    def submit(layout, row, _types, **_kwargs):
        if layout in ('phase_metadata', 'iteration_metadata'):
            columns = storage.schema('raw_' + layout)
            storage._insert('raw_' + layout, [dict(zip([n for n, _ in columns], row))], columns)

    runtime = MegatronScheduleRuntime(FakePropagator(), host_engine=SimpleNamespace(submit_record=submit))
    runtime.record_format = MegatronRecordFormat('raw', producer_rank=0)
    runtime.producer_rank = 0
    runtime.adaptor = SimpleNamespace(model_id='r', begin_attempt=lambda **kw: None,
                                      end_attempt=lambda **kw: None, clear_current_event=lambda: None)
    for start in (1, 3):  # in-loop validation at the last iteration, then the final one
        runtime.enter_phase('valid', training_iteration_id_start=4, training_iteration_id_end=5,
                            global_batch_id_start=start)
        for _ in range(2):
            runtime.begin_iteration(1, forward_only=True)
            runtime.end_iteration()
    runtime.seal_current_phase()
    poller = EventPoller(storage, run_id='r', expected_ranks=[0])
    events = [e for e in poller.candidates() if e.event == 'validation_end']
    assert [(e.training_iteration, e.eval_index) for e in events] == [(4, 0), (4, 1)]
    assert [(poller.ready(e).start, poller.ready(e).end) for e in events] == [(1, 3), (3, 5)]


def test_layers_scope_keeps_model_level_rows(storage):
    seed(storage, 'data', [('layer_no', 'Int64'), ('value', 'Float64')],
         [{'layer_no': 2, 'value': 2.0}, {'layer_no': 3, 'value': 3.0}, {'layer_no': -1, 'value': -1.0}])
    event = Event('r', 'validation_end', 'valid', 1)

    def layers(query):
        return sorted(row.layer_no for row in storage.read(query, event, {}))

    assert layers({'from': {'table': 'data'}, 'select': ['*'], 'scope': {'layers': [-1]}}) == [-1, 3]
    assert layers({'from': {'table': 'data'}, 'select': ['*'], 'scope': {'layers': [-1]},
                   'where': {'layer_no': {'ge': 0}}}) == [3]


@pytest.mark.parametrize('phase', ['train', 'valid'])
def test_phase_range_reads_advancing_attempts_only(storage, phase):
    coords = capture_tables(storage)
    attempts = {'train': [(1, 0, 1), (2, 0, 0), (2, 1, 1), (3, 0, 1)],
                'valid': [(1, 0, 1), (2, 0, 1), (3, 0, 1)]}[phase]
    for batch, attempt, status in attempts:
        payload(storage, coords, 0, attempt, batch=batch, phase=phase)
        iteration_meta(storage, 0, attempt, 1, status=status, batch=batch, phase=phase)
    event = Event('r', 'phase_end' if phase == 'train' else 'validation_end', phase, 3, start=1, end=4)
    rows = storage.read({'from': {'table': 'raw'}, 'select': ['*'], 'scope': {'event': 'current'}}, event, {})
    expected = [(b, a) for b, a, status in attempts if status == 1]
    assert sorted((r.global_batch_id, r.attempt_id) for r in rows) == expected


FAIL_ROOT = []


def failing_identity(rows):
    CALLS.append('failing_identity')
    if FAIL_ROOT:
        raise RuntimeError('root failed')
    return (rows,)


class _ReadyPoller:
    def __init__(self, events, run_id='r'):
        self.run_id = run_id
        self.events = events

    def candidates(self):
        return list(self.events)

    def ready(self, event, previous=()):
        return replace(event, start=event.training_iteration, end=event.training_iteration + 1)


def _value_columns():
    return [{'name': 'id', 'type': 'Int64'}, {'name': 'value', 'type': 'Float64'}]


def _rows(storage, table):
    if storage.client.execute('EXISTS TABLE ' + storage.table(table)) == [(0,)]:
        return 0
    return storage.client.execute('SELECT count() FROM ' + storage.table(table))[0][0]


def test_restarted_worker_skips_completed_events(storage):
    CALLS.clear()
    seed(storage, 'data', [('id', 'Int64'), ('value', 'Float64')], [{'id': 1, 'value': 2.0}])
    one = declaration('one', outputs=[{'table': 'one_out', 'columns': _value_columns()}])
    two = declaration('two', outputs=[{'table': 'two_out', 'columns': _value_columns()}])
    registry = parse_config({'signals': [one, two]})
    poller = _ReadyPoller([Event('r', 'validation_end', 'valid', i) for i in (1, 2, 3)])
    assert len(SignalWorker(registry, storage).poll_once(poller)) == 6
    assert CALLS == ['identity'] * 6
    assert SignalWorker(registry, storage).poll_once(poller) == []
    assert CALLS == ['identity'] * 6
    assert (_rows(storage, 'one_out'), _rows(storage, 'two_out')) == (3, 3)


def test_failing_root_writes_nothing_for_its_event(storage):
    CALLS.clear()
    seed(storage, 'data', [('id', 'Int64'), ('value', 'Float64')], [{'id': 1, 'value': 2.0}])
    upstream = declaration('up', 'on_demand', outputs=[{'table': 'up_out', 'columns': _value_columns()},
                                                       {'signal': 'v', 'columns': _value_columns()}])
    upstream['transform'] = 'tests.test_signals:pair'
    root = declaration(source={'signal': 'v'}, transform='failing_identity',
                       outputs=[{'table': 'root_out', 'columns': _value_columns()}])
    registry = parse_config({'signals': [root, upstream]})
    poller = _ReadyPoller([Event('r', 'validation_end', 'valid', 1)])
    FAIL_ROOT.append(True)
    try:
        with pytest.raises(RuntimeError, match='root failed'):
            SignalWorker(registry, storage).poll_once(poller)
    finally:
        FAIL_ROOT.clear()
    assert (_rows(storage, 'up_out'), _rows(storage, 'root_out')) == (0, 0)
    assert _rows(storage, 'raw_signal_complete') == 0
    assert len(SignalWorker(registry, storage).poll_once(poller)) == 1
    assert (_rows(storage, 'up_out'), _rows(storage, 'root_out')) == (1, 1)


def pair(rows):
    CALLS.append('pair')
    return (rows, rows)


def test_empty_result_is_recorded_and_not_recomputed(storage):
    CALLS.clear()
    seed(storage, 'data', [('id', 'Int64'), ('value', 'Float64')], [])
    registry = parse_config({'signals': [declaration()]})
    poller = _ReadyPoller([Event('r', 'validation_end', 'valid', 1)])
    assert len(SignalWorker(registry, storage).poll_once(poller)) == 1
    assert SignalWorker(registry, storage).poll_once(poller) == []
    assert CALLS == ['identity']


def test_on_demand_table_output_is_written_once_per_event(storage):
    CALLS.clear()
    seed(storage, 'data', [('id', 'Int64'), ('value', 'Float64')], [{'id': 1, 'value': 2.0}])
    upstream = declaration('up', 'on_demand', transform='pair',
                           outputs=[{'table': 'up_out', 'columns': _value_columns()},
                                    {'signal': 'v', 'columns': _value_columns()}])
    one = declaration('one', source={'signal': 'v'}, outputs=[{'table': 'one_out', 'columns': _value_columns()}])
    two = declaration('two', source={'signal': 'v'}, outputs=[{'table': 'two_out', 'columns': _value_columns()}])
    registry = parse_config({'signals': [one, two, upstream]})
    SignalWorker(registry, storage).poll_once(_ReadyPoller([Event('r', 'validation_end', 'valid', 1)]))
    assert CALLS.count('pair') == 1
    assert (_rows(storage, 'up_out'), _rows(storage, 'one_out'), _rows(storage, 'two_out')) == (1, 1, 1)


def test_cache_marker_is_not_written_for_a_failing_event(storage):
    CALLS.clear()
    seed(storage, 'data', [('id', 'Int64'), ('value', 'Float64')], [{'id': 1, 'value': 2.0}])
    upstream = declaration('up', 'on_demand', transform='pair',
                           outputs=[{'table': 'up_out', 'columns': _value_columns()},
                                    {'signal': 'v', 'columns': _value_columns()}])
    upstream['cache'] = {'mode': 'once'}
    root = declaration(source={'signal': 'v'}, transform='failing_identity',
                       outputs=[{'table': 'root_out', 'columns': _value_columns()}])
    registry = parse_config({'signals': [root, upstream]})
    poller = _ReadyPoller([Event('r', 'validation_end', 'valid', 1)])
    FAIL_ROOT.append(True)
    try:
        with pytest.raises(RuntimeError, match='root failed'):
            SignalWorker(registry, storage).poll_once(poller)
    finally:
        FAIL_ROOT.clear()
    assert _rows(storage, 'up_out') == 0
    assert _rows(storage, 'raw_signal_cache_once_complete') == 0
    SignalWorker(registry, storage).poll_once(poller)
    assert (_rows(storage, 'up_out'), _rows(storage, 'root_out')) == (1, 1)


def test_completion_rows_are_per_run(storage):
    CALLS.clear()
    seed(storage, 'data', [('id', 'Int64'), ('value', 'Float64')], [{'id': 1, 'value': 2.0}])
    registry = parse_config({'signals': [declaration()]})
    SignalWorker(registry, storage).poll_once(_ReadyPoller([Event('r', 'validation_end', 'valid', 1)]))
    other = _ReadyPoller([Event('other', 'validation_end', 'valid', 1)], run_id='other')
    assert len(SignalWorker(registry, storage).poll_once(other)) == 1
    assert CALLS == ['identity', 'identity']


def _weight_root(trigger, via_helper=False, act_name='query_projection_weight', table='raw'):
    reader = {'from': {'table': table}, 'select': ['*'], 'where': {'act_name': act_name},
              'scope': {'event': 'current'}}
    if not via_helper:
        root = dict(name='root', trigger=trigger, inputs=[reader],
                    transform='tests.test_signals:identity',
                    output=[{'table': 'result', 'columns': _value_columns()}])
        return {'signals': [root]}
    helper = dict(name='helper', trigger={'event': 'on_demand'}, inputs=[reader],
                  transform='tests.test_signals:identity',
                  output=[{'signal': 'w', 'columns': _value_columns()}])
    middle = declaration('middle', 'on_demand', source={'signal': 'w'},
                         outputs=[{'signal': 'm', 'columns': _value_columns()}])
    root = declaration(source={'signal': 'm'})
    root['trigger'] = trigger
    return {'signals': [root, middle, helper]}


@pytest.mark.parametrize('document', [
    _weight_root({'event': 'validation_end'}),
    _weight_root({'event': 'iteration_end'}, act_name='grad_norm', table='raw_scalar_float'),
    _weight_root({'event': 'phase_end'}, via_helper=True),
], ids=['validation_end', 'iteration_end_without_phase', 'through_on_demand_signals'])
def test_worker_rejects_current_reads_of_train_only_rows_outside_train(document):
    from dmi_megatron_integration.signals.capture import check_train_only_current_reads
    with pytest.raises(ValueError, match="phase: train"):
        check_train_only_current_reads(parse_config(document), base_table='raw')


def test_worker_accepts_train_rooted_current_reads():
    from dmi_megatron_integration.signals.capture import check_train_only_current_reads
    from dmi_megatron_integration.signals.config import load_config
    check_train_only_current_reads(
        parse_config(_weight_root({'event': 'iteration_end', 'phase': 'train'}, via_helper=True)),
        base_table='raw')
    root = os.path.join(os.path.dirname(__file__), '..', 'examples', 'signals')
    sys.path.insert(0, root)
    try:
        check_train_only_current_reads(load_config(os.path.join(root, 'monitoring.yaml')),
                                       base_table='dmi_training_tensors')
    finally:
        sys.path.remove(root)


def test_worker_main_rejects_train_only_reads_before_connecting(tmp_path, monkeypatch):
    import yaml
    from dmi_megatron_integration.signals import __main__ as worker_main
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(_weight_root({'event': 'validation_end'}, table='dmi_training_tensors')))
    monkeypatch.setattr(sys, 'argv', ['worker', str(path), '--run-id', 'r', '--producer-ranks', '0'])
    import clickhouse_driver

    def no_connection(*args, **kwargs):
        raise AssertionError('the worker connected before checking its configuration')

    monkeypatch.setattr(clickhouse_driver, 'Client', no_connection)
    with pytest.raises(ValueError, match='phase: train'):
        worker_main.main()


def test_training_capture_planning_does_not_check_worker_reads():
    from dmi_megatron_integration.signals.capture import compile_capture_plan
    plan = compile_capture_plan(_weight_root({'event': 'validation_end'}, table='raw'), base_table='raw')
    assert 'q-weights' in plan['valid']


@pytest.mark.parametrize('trigger,message', [
    ({'event': 'iteration_end', 'phase': 'trian'}, 'invalid trigger phase'),
    ({'event': 'iteration_end', 'phase': ['train']}, 'invalid trigger phase'),
    ({'event': 'validation_end', 'phase': 'train'}, 'conflicts with its event'),
])
def test_config_rejects_trigger_phases_that_never_fire(trigger, message):
    document = declaration()
    document['trigger'] = trigger
    with pytest.raises(ValueError, match=message):
        parse_config({'signals': [document]})


@pytest.mark.parametrize('trigger', [
    {'event': 'iteration_end', 'phase': 'train'},
    {'event': 'validation_end', 'phase': 'valid'},
    {'event': 'validation_end'},
])
def test_config_accepts_valid_trigger_phases(trigger):
    document = declaration()
    document['trigger'] = trigger
    parse_config({'signals': [document]})


def test_config_rejects_unknown_scope_phase():
    document = declaration()
    document['inputs'][0]['scope'] = {'phase': 'trian'}
    with pytest.raises(ValueError, match='scope.phase'):
        parse_config({'signals': [document]})
    document['inputs'][0]['scope'] = {'phase': 'valid'}
    parse_config({'signals': [document]})


def with_params(rows, *, scale, label='none'):
    CALLS.append(('with_params', scale, label))
    return ([{'id': row.id, 'value': row.value * scale} for row in rows],)


class _MemoryStorage:
    """Worker-facing storage double: every input query returns the same rows."""

    def __init__(self, rows):
        self.rows, self.written = rows, []

    def load_completed(self, run_id):
        return set()

    def record_completed(self, run_id, keys):
        pass

    def read(self, query, event, virtuals):
        return [Row(row) for row in self.rows]

    def write(self, output, rows):
        self.written.append((output.name, rows))


def test_params_are_passed_as_keyword_arguments():
    document = declaration(transform='with_params')
    document['params'] = {'scale': 3, 'label': 'x'}
    registry = parse_config({'signals': [document]})
    assert registry.signals['root'].params == {'scale': 3, 'label': 'x'}
    storage = _MemoryStorage([{'id': 1, 'value': 2.0}])
    CALLS.clear()
    SignalWorker(registry, storage).execute('root', Event('r', 'validation_end', 'valid', 1))
    assert CALLS == [('with_params', 3, 'x')]
    [(name, rows)] = storage.written
    assert name == 'result' and [dict(row) for row in rows] == [{'id': 1, 'value': 6.0}]


def test_signal_without_params_is_called_positionally():
    outputs = [{'table': 'result', 'columns': [{'name': 'id', 'type': 'Int64'}, {'name': 'score', 'type': 'Float64'}]}]
    registry = parse_config({'signals': [declaration(transform='selected', outputs=outputs)]})
    assert registry.signals['root'].params == {}
    storage = _MemoryStorage([{'id': 1, 'value': 2.0}])
    CALLS.clear()
    SignalWorker(registry, storage).execute('root', Event('r', 'validation_end', 'valid', 1))
    assert CALLS == ['selected']


@pytest.mark.parametrize('params', [[1, 2], 'scale', {'not-an-identifier': 1}])
def test_config_rejects_invalid_params(params):
    document = declaration(transform='with_params')
    document['params'] = params
    with pytest.raises(ValueError, match='params'):
        parse_config({'signals': [document]})


@pytest.mark.parametrize('bounds', [{'previous': 0}, {'previous': -1}, {'previous': True},
                                    {'previous': 1, 'from': 0}, {'previous': 1, 'through': 3}])
def test_config_rejects_invalid_previous_scope(bounds):
    document = declaration(event='iteration_end')
    document['inputs'][0]['scope'] = {'training_iteration': bounds}
    with pytest.raises(ValueError, match='previous'):
        parse_config({'signals': [document]})


def test_config_rejects_previous_with_current_event():
    document = declaration(event='iteration_end')
    document['inputs'][0]['scope'] = {'event': 'current', 'training_iteration': {'previous': 1}}
    with pytest.raises(ValueError, match='previous'):
        parse_config({'signals': [document]})


def _train_iteration(storage, coords, batch, attempts, first=1):
    """Seed payload rows and iteration metadata; the last attempt advances.

    ``first`` is the first train step of the process that ran ``batch``.
    """
    columns = storage.schema('raw_iteration_metadata')
    names = [n for n, _ in columns]
    for attempt in attempts:
        payload(storage, coords, 0, attempt, batch=batch, phase='train')
    for attempt in attempts:
        if attempt < 0:
            continue
        status = 1 if attempt == attempts[-1] else 0
        values = ('r', 'train', batch, batch, 0, 0, attempt, status, 0, 1, first)
        storage._insert('raw_iteration_metadata', [dict(zip(names, values))], columns)


def test_previous_scope_reads_the_earlier_advancing_attempt(storage):
    coords = capture_tables(storage)
    _train_iteration(storage, coords, 4, [-1])  # initial snapshot, not an attempt
    _train_iteration(storage, coords, 5, [0])
    _train_iteration(storage, coords, 6, [0, 1])  # attempt 0 retried
    _train_iteration(storage, coords, 7, [0])
    query = {'from': {'table': 'raw'}, 'select': ['*'], 'scope': {'training_iteration': {'previous': 1}}}
    event = Event('r', 'iteration_end', 'train', 7, global_batch_id=7, attempt_id=0)
    rows = storage.read(query, event, {})
    assert {(r.global_batch_id, r.attempt_id) for r in rows} == {(6, 1)}
    query['scope']['training_iteration']['previous'] = 2
    assert {(r.global_batch_id, r.attempt_id) for r in storage.read(query, event, {})} == {(5, 0)}
    first = Event('r', 'iteration_end', 'train', 5, global_batch_id=5, attempt_id=0)
    query['scope']['training_iteration']['previous'] = 1
    assert storage.read(query, first, {}) == []


def test_previous_scope_requires_a_train_iteration_root(storage):
    capture_tables(storage)
    query = {'from': {'table': 'raw'}, 'select': ['*'], 'scope': {'training_iteration': {'previous': 1}}}
    with pytest.raises(ValueError, match='previous'):
        storage.read(query, Event('r', 'validation_end', 'valid', 7), {})


def count_rows(rows):
    return ([{'n': len(rows)}],)


def current_and_previous(current, previous):
    return ([{'current': current[0].n, 'previous': previous[0].n}],)


def _count_signal(name, scope, output):
    return dict(name=name, trigger={'event': 'on_demand'},
                inputs=[{'from': {'table': 'raw'}, 'select': ['*'], 'scope': scope}],
                transform='tests.test_signals:count_rows',
                output=[{'signal': output, 'columns': [{'name': 'n', 'type': 'Int64'}]}])


def _previous_worker(storage):
    """A train root whose previous-iteration read is reached through a helper."""
    root = dict(name='pair', trigger={'event': 'iteration_end', 'phase': 'train'},
                inputs=[{'from': {'signal': 'current_n'}, 'select': ['*']},
                        {'from': {'signal': 'previous_n'}, 'select': ['*']}],
                transform='tests.test_signals:current_and_previous',
                output=[{'table': 'pair_out', 'columns': [{'name': 'current', 'type': 'Int64'},
                                                          {'name': 'previous', 'type': 'Int64'}]}])
    registry = parse_config({'signals': [root, _count_signal('cur', {'event': 'current'}, 'current_n'),
                                         _count_signal('prev', {'training_iteration': {'previous': 1}}, 'previous_n')]})
    assert registry.previous['pair'] == {1}
    return SignalWorker(registry, storage), EventPoller(storage, run_id='r', expected_ranks=[0])


def test_phase_waits_for_late_iteration_metadata(storage):
    coords = capture_tables(storage)
    root = dict(name='phase_count', trigger={'event': 'phase_end', 'phase': 'train'},
                inputs=[{'from': {'table': 'raw'}, 'select': ['*'], 'scope': {'event': 'current'}}],
                transform='tests.test_signals:count_rows',
                output=[{'table': 'phase_count_out', 'columns': [{'name': 'n', 'type': 'Int64'}]}])
    worker = SignalWorker(parse_config({'signals': [root]}), storage)
    poller = EventPoller(storage, run_id='r', expected_ranks=[0])
    payload(storage, coords, 0, 0)
    payload(storage, coords, 0, 1)  # Attempt 0 was retried by attempt 1.
    columns = storage.schema('raw_phase_metadata')
    storage._insert('raw_phase_metadata', [dict(zip([n for n, _ in columns], ('r', 'train', 1, 0, 0, 'exit', 1, 2, 2)))], columns)
    assert worker.poll_once(poller) == []  # Payload complete, no attempt metadata yet.
    iteration_meta(storage, 0, 1, 1)
    assert worker.poll_once(poller) == []  # The retried attempt's metadata is still missing.
    iteration_meta(storage, 0, 0, 1, status=0)
    assert [name for name, _ in worker.poll_once(poller)] == ['phase_count']
    assert storage.client.execute('SELECT n FROM ' + storage.table('phase_count_out')) == [(1,)]


def test_previous_scope_waits_for_a_late_previous_iteration(storage):
    coords = capture_tables(storage)
    worker, poller = _previous_worker(storage)
    _train_iteration(storage, coords, 2, [0])
    iteration_meta(storage, 0, 0, 1, batch=1)  # Iteration 1 ran; its payload is late.
    assert worker.poll_once(poller) == []
    payload(storage, coords, 0, 0, batch=1, phase='train')
    assert sorted(e.global_batch_id for _, e in worker.poll_once(poller)) == [1, 2]
    rows = storage.client.execute('SELECT current, previous FROM ' + storage.table('pair_out'))
    assert sorted(rows) == [(1, 0), (1, 1)]


def test_previous_scope_allows_an_absent_predecessor(storage):
    coords = capture_tables(storage)
    worker, poller = _previous_worker(storage)
    _train_iteration(storage, coords, 4, [-1])  # Initial snapshot only: no iteration 4 in this run.
    _train_iteration(storage, coords, 5, [0], first=5)  # First step after resuming from 4.
    assert [e.global_batch_id for _, e in worker.poll_once(poller)] == [5]
    assert storage.client.execute('SELECT current, previous FROM ' + storage.table('pair_out')) == [(1, 0)]


@pytest.mark.parametrize('kind, expected', [
    ('inner', [(1, 1)]),
    ('left', [(1, 1), (2, 0)]),
    ('right', [(0, 4), (1, 1)]),
    ('full', [(0, 4), (1, 1), (2, 0)]),
])
def test_joins_filter_each_input_before_joining(storage, kind, expected):
    columns = [('model_id', 'String'), ('id', 'Int64')]
    seed(storage, 'left_in', columns, [{'model_id': 'r', 'id': 1}, {'model_id': 'r', 'id': 2},
                                       {'model_id': 'other', 'id': 4}])
    seed(storage, 'right_in', columns, [{'model_id': 'r', 'id': 1}, {'model_id': 'r', 'id': 4},
                                        {'model_id': 'other', 'id': 2}])
    query = {'from': {'table': 'left_in', 'as': 'a'},
             'joins': [{'type': kind, 'from': {'table': 'right_in', 'as': 'b'},
                        'on': [{'left': 'a.id', 'op': '=', 'right': 'b.id'}]}],
             'select': [{'column': 'a.id', 'as': 'a_id'}, {'column': 'b.id', 'as': 'b_id'}]}
    event = Event('r', 'validation_end', 'valid', 1)
    assert sorted((r.a_id, r.b_id) for r in storage.read(query, event, {})) == expected
    query['where'] = {'b.id': 0}  # Explicit predicates apply to the joined rows.
    assert sorted((r.a_id, r.b_id) for r in storage.read(query, event, {})) == [x for x in expected if x[1] == 0]


def _metadata_row(storage, *, phase, batch, training, rank=0, attempt=0, status=1, count=1, first=1,
                  eval_index=0, model='r'):
    columns = storage.schema('raw_iteration_metadata')
    values = (model, phase, batch, training, eval_index, rank, attempt, status, 0, count, first)
    storage._insert('raw_iteration_metadata', [dict(zip([n for n, _ in columns], values))], columns)


def _phase_row(storage, *, phase, training, boundary, start, end, count=0, rank=0, eval_index=0):
    columns = storage.schema('raw_phase_metadata')
    values = ('r', phase, training, eval_index, rank, boundary, start, end, count)
    storage._insert('raw_phase_metadata', [dict(zip([n for n, _ in columns], values))], columns)


def test_previous_scope_waits_for_late_metadata_of_an_in_run_predecessor(storage):
    coords = capture_tables(storage)
    worker, poller = _previous_worker(storage)
    payload(storage, coords, 0, 0, batch=1, phase='train')  # Iteration 1 ran; its metadata is late.
    _train_iteration(storage, coords, 2, [0])
    assert worker.poll_once(poller) == []
    _metadata_row(storage, phase='train', batch=1, training=1)
    assert sorted(e.global_batch_id for _, e in worker.poll_once(poller)) == [1, 2]
    rows = storage.client.execute('SELECT current, previous FROM ' + storage.table('pair_out'))
    assert sorted(rows) == [(1, 0), (1, 1)]


def test_previous_scope_after_resume_waits_for_a_checkpoint_step_with_metadata(storage):
    coords = capture_tables(storage)
    worker, poller = _previous_worker(storage)
    _metadata_row(storage, phase='train', batch=4, training=4)  # Step 4 ran before the resume.
    _train_iteration(storage, coords, 5, [0], first=5)
    event = Event('r', 'iteration_end', 'train', 5, 5)
    assert poller.ready(event, frozenset({1})) is None
    payload(storage, coords, 0, 0, batch=4, phase='train')
    assert poller.ready(event, frozenset({1})) is not None
    assert [e.global_batch_id for _, e in worker.poll_once(poller)] == [5]  # Step 3 of step 4's process is absent.
    assert storage.client.execute('SELECT current, previous FROM ' + storage.table('pair_out')) == [(1, 1)]


def test_previous_scope_waits_for_late_predecessor_after_train_reentry(storage):
    coords = capture_tables(storage)
    poller = EventPoller(storage, run_id='r', expected_ranks=[0])
    _train_iteration(storage, coords, 1, [0])
    payload(storage, coords, 0, 0, batch=2, phase='train')  # Step 2 ran; its metadata is late.
    _metadata_row(storage, phase='valid', batch=1, training=2)  # Validation after step 2.
    payload(storage, coords, 0, 0, batch=1, phase='valid')
    _train_iteration(storage, coords, 3, [0])
    event = Event('r', 'iteration_end', 'train', 3, 3)
    assert poller.ready(event, frozenset({1})) is None
    _metadata_row(storage, phase='train', batch=2, training=2)
    assert poller.ready(event, frozenset({1})) is not None


def test_previous_scope_across_resume_blocks_only_on_in_run_steps(storage):
    coords = capture_tables(storage)
    poller = EventPoller(storage, run_id='r', expected_ranks=[0])
    payload(storage, coords, 0, 0, batch=5, phase='train')  # Resumed from 4; step 5 metadata is late.
    _train_iteration(storage, coords, 6, [0], first=5)
    event = Event('r', 'iteration_end', 'train', 6, 6)
    assert poller.ready(event, frozenset({1, 2})) is None
    _metadata_row(storage, phase='train', batch=5, training=5, first=5)
    assert poller.ready(event, frozenset({1, 2})) is not None  # Step 4 did not run in this process.


def _resume_cleanup_sql():
    from pathlib import Path
    text = (Path(__file__).parents[1] / 'docs' / 'SIGNALS.md').read_text()
    section = text[text.index('## Resume from a checkpoint'):]
    block = section[section.index('```sql\n') + len('```sql\n'):]
    return block[:block.index('```')]


def test_documented_resume_cleanup_removes_steps_after_the_checkpoint(storage):
    from clickhouse_driver import Client
    coords = capture_tables(storage)
    storage.create('raw_eval_phase_boundary', [('model_id', 'String'), ('training_iteration_id', 'Int64'),
                                               ('phase', 'String'), ('eval_index', 'Int32'),
                                               ('boundary_type', 'String'), ('next_global_batch_id', 'Int64')])
    scalar = coords + [('value', 'Float64')]
    # A process ran steps 1-5 with validation after steps 2 and 4 and stopped at step 5.
    for step in range(1, 6):
        payload(storage, coords, 0, 0, batch=step, phase='train')
        _metadata_row(storage, phase='train', batch=step, training=step, count=2)
        row = {n: 0 for n, _ in coords}
        row.update(model_id='r', act_name='grad_norm', direction='iter', phase='train', global_batch_id=step)
        storage._insert('raw_scalar_float', [dict(row, value=float(step))], scalar)
        storage.record_completed('r', [('pair', 'iteration_end', 'train', step, step, 0)])
    for training, batch in ((2, 1), (4, 2)):
        _metadata_row(storage, phase='valid', batch=batch, training=training)
        payload(storage, coords, 0, 0, batch=batch, phase='valid')
        for boundary, start, end in (('entry', batch, batch), ('exit', batch, batch + 1)):
            _phase_row(storage, phase='valid', training=training, boundary=boundary, start=start, end=end, count=1)
        columns = storage.schema('raw_eval_phase_boundary')
        storage._insert('raw_eval_phase_boundary', [dict(zip([n for n, _ in columns], ('r', training, 'valid', 0, 'exit', batch + 1)))], columns)
        storage.record_completed('r', [('val', 'validation_end', 'valid', training, 0, 0)])
    for training, start, end in ((2, 1, 3), (4, 3, 5)):
        _phase_row(storage, phase='train', training=training, boundary='exit', start=start, end=end, count=end - start)
    payload(storage, coords, 0, 0, batch=4, model='other')  # Another run is untouched.
    _metadata_row(storage, phase='train', batch=4, training=4, model='other')

    def rows(table, *columns):
        return sorted(storage.client.execute(f"SELECT {', '.join(columns)} FROM {storage.table(table)}"))

    sql = _resume_cleanup_sql().replace('dmi_training_tensors', 'raw')
    sql = sql.replace('{run:String}', "'r'").replace('{checkpoint:Int64}', '2')
    client = Client('localhost', database=storage.database)
    try:
        for statement in sql.split(';'):
            if statement.strip():
                client.execute(statement)
    finally:
        client.disconnect()
    assert rows('raw', 'model_id', 'phase', 'global_batch_id') == [
        ('other', 'train', 4), ('r', 'train', 1), ('r', 'train', 2), ('r', 'valid', 1)]
    assert rows('raw_scalar_float', 'global_batch_id') == [(1,), (2,)]
    assert rows('raw_iteration_metadata', 'model_id', 'phase', 'training_iteration_id') == [
        ('other', 'train', 4), ('r', 'train', 1), ('r', 'train', 2), ('r', 'valid', 2)]
    assert rows('raw_phase_metadata', 'phase', 'training_iteration_id', 'boundary_type') == [
        ('train', 2, 'exit'), ('valid', 2, 'entry'), ('valid', 2, 'exit')]
    assert rows('raw_eval_phase_boundary', 'training_iteration_id') == [(2,)]
    assert storage.load_completed('r') == {('pair', 'iteration_end', 'train', 1, 1, 0),
                                           ('pair', 'iteration_end', 'train', 2, 2, 0),
                                           ('val', 'validation_end', 'valid', 2, 0, 0)}

    # The resumed process reruns step 3 with new values.
    poller = EventPoller(storage, run_id='r', expected_ranks=[0])
    payload(storage, coords, 0, 0, batch=3, phase='train', data=b'\x00\x00\x80\x3f')
    _metadata_row(storage, phase='train', batch=3, training=3, first=3)
    event = poller.ready(Event('r', 'iteration_end', 'train', 3, 3), frozenset({1}))
    assert event is not None
    current = storage.read({'from': {'table': 'raw'}, 'select': ['*'], 'scope': {'event': 'current'}}, event, {})
    assert [row.value.tolist() for row in current] == [[1.0]]
    previous = {'from': {'table': 'raw'}, 'select': ['*'], 'scope': {'training_iteration': {'previous': 1}}}
    assert [row.global_batch_id for row in storage.read(previous, event, {})] == [2]


@pytest.mark.parametrize('join_use_nulls', [0, 1])
def test_readiness_treats_a_missing_rank_as_not_ready_under_both_join_settings(storage, join_use_nulls):
    storage.client.settings['join_use_nulls'] = join_use_nulls
    assert int(storage.client.execute("SELECT getSetting('join_use_nulls')")[0][0]) == join_use_nulls
    capture_tables(storage)
    poller = EventPoller(storage, run_id='r', expected_ranks=[0, 1])
    iteration_meta(storage, 0, 0, 0, batch=1)
    iteration_meta(storage, 0, 0, 0, batch=2)
    iteration_meta(storage, 1, 0, 0, batch=2)
    step1 = Event('r', 'iteration_end', 'train', 1, 1)
    step2 = Event('r', 'iteration_end', 'train', 2, 2)
    assert poller.ready(step1) is None
    assert poller.ready(step2) is not None
    assert poller.ready(step2, frozenset({1})) is None
    iteration_meta(storage, 1, 0, 0, batch=1)
    assert poller.ready(step2, frozenset({1})) is not None
    # Rank 1 published its exit but not its iteration metadata.
    validation = Event('r', 'validation_end', 'valid', 7)
    for rank in (0, 1):
        _phase_row(storage, phase='valid', training=7, boundary='exit', start=1, end=2, rank=rank)
    _metadata_row(storage, phase='valid', batch=1, training=7, count=0)
    assert poller.ready(validation) is None
    _metadata_row(storage, phase='valid', batch=1, training=7, count=0, rank=1)
    assert poller.ready(validation) is not None
    # A pass that ran no batches is ready on its exit rows alone.
    empty = Event('r', 'validation_end', 'valid', 8)
    for rank in (0, 1):
        _phase_row(storage, phase='valid', training=8, boundary='exit', start=2, end=2, rank=rank)
    assert poller.ready(empty) is not None


def test_zero_count_phase_waits_for_every_batch_metadata_of_every_rank(storage):
    capture_tables(storage)
    root = dict(name='meta_count', trigger={'event': 'validation_end'},
                inputs=[{'from': {'table': 'raw_iteration_metadata'}, 'select': ['*'], 'scope': {'event': 'current'}}],
                transform='tests.test_signals:count_rows',
                output=[{'table': 'meta_count_out', 'columns': [{'name': 'n', 'type': 'Int64'}]}])
    worker = SignalWorker(parse_config({'signals': [root]}), storage)
    poller = EventPoller(storage, run_id='r', expected_ranks=[0, 1])
    for rank in (0, 1):
        _phase_row(storage, phase='valid', training=6, boundary='exit', start=1, end=3, rank=rank)
        _metadata_row(storage, phase='valid', batch=1, training=6, count=0, rank=rank)
    _metadata_row(storage, phase='valid', batch=2, training=6, count=0, rank=0)
    assert worker.poll_once(poller) == []
    _metadata_row(storage, phase='valid', batch=2, training=6, count=0, rank=1)
    assert [(name, e.start, e.end) for name, e in worker.poll_once(poller)] == [('meta_count', 1, 3)]
    assert storage.client.execute('SELECT n FROM ' + storage.table('meta_count_out')) == [(4,)]


def test_phase_ending_in_an_aborted_step_is_ready(storage):
    capture_tables(storage)
    root = dict(name='meta_count', trigger={'event': 'phase_end', 'phase': 'train'},
                inputs=[{'from': {'table': 'raw_iteration_metadata'}, 'select': ['*'], 'scope': {'event': 'current'}}],
                transform='tests.test_signals:count_rows',
                output=[{'table': 'meta_count_out', 'columns': [{'name': 'n', 'type': 'Int64'}]}])
    worker = SignalWorker(parse_config({'signals': [root]}), storage)
    poller = EventPoller(storage, run_id='r', expected_ranks=[0])
    _phase_row(storage, phase='train', training=2, boundary='exit', start=1, end=3, rank=0)
    _metadata_row(storage, phase='train', batch=1, training=1, count=0, rank=0)
    assert worker.poll_once(poller) == []
    # The last step ended in a controlled abort: it has no advancing attempt.
    _metadata_row(storage, phase='train', batch=2, training=2, count=0, rank=0, status=-1)
    assert [(name, e.start, e.end) for name, e in worker.poll_once(poller)] == [('meta_count', 1, 3)]


def test_outer_join_returns_none_for_an_unmatched_tensor(storage):
    import torch
    seed(storage, 'lt', [('id', 'Int64')], [{'id': 1}, {'id': 2}])
    seed(storage, 'rt', [('id', 'Int64'), ('x', 'Tensor')], [{'id': 1, 'x': torch.empty(0, dtype=torch.float32)}])
    query = {'from': {'table': 'lt', 'as': 'l'},
             'joins': [{'type': 'left', 'from': {'table': 'rt', 'as': 'r'},
                        'on': [{'left': 'l.id', 'op': '=', 'right': 'r.id'}]}],
             'select': [{'column': 'l.id', 'as': 'id'}, {'column': 'r.x', 'as': 'x'}], 'order_by': ['id']}
    rows = storage.read(query, Event('r', 'validation_end', 'valid', 1), {})
    assert [row.id for row in rows] == [1, 2]
    assert rows[0].x.dtype is torch.float32 and rows[0].x.shape == (0,)
    assert rows[1].x is None


def test_previous_scope_reads_only_the_advancing_train_iteration_metadata(storage):
    capture_tables(storage)
    _metadata_row(storage, phase='train', batch=1, training=1, attempt=0, status=0)
    _metadata_row(storage, phase='train', batch=1, training=1, attempt=1)
    _metadata_row(storage, phase='valid', batch=1, training=1)
    _metadata_row(storage, phase='train', batch=2, training=2)
    event = Event('r', 'iteration_end', 'train', 2, 2)
    query = {'from': {'table': 'raw_iteration_metadata'}, 'select': ['*'],
             'scope': {'training_iteration': {'previous': 1}}}
    assert [(r.phase, r.attempt_id, r.status) for r in storage.read(query, event, {})] == [('train', 1, 1)]
    # Other tables keyed by training iteration keep every row of that iteration.
    seed(storage, 'derived', [('run_id', 'String'), ('phase', 'String'), ('training_iteration_id', 'Int64')],
         [{'run_id': 'r', 'phase': phase, 'training_iteration_id': 1} for phase in ('train', 'valid')])
    query['from'] = {'table': 'derived'}
    assert sorted(r.phase for r in storage.read(query, event, {})) == ['train', 'valid']


def test_current_phase_metadata_is_limited_to_the_event_pass(storage):
    capture_tables(storage)
    for eval_index, start in ((0, 1), (1, 3)):
        for boundary, end in (('entry', start), ('exit', start + 2)):
            _phase_row(storage, phase='valid', training=5, boundary=boundary, start=start, end=end,
                       count=4, eval_index=eval_index)
    query = {'from': {'table': 'raw_phase_metadata'}, 'select': ['*'], 'where': {'boundary_type': 'exit'},
             'scope': {'event': 'current'}}
    event = Event('r', 'validation_end', 'valid', 5, eval_index=1, start=3, end=5)
    assert [(r.eval_index, r.global_batch_id_start) for r in storage.read(query, event, {})] == [(1, 3)]
