"""Root lifecycle readiness. On-demand nodes have no independent readiness gate."""
from dataclasses import dataclass, replace
from .storage import quote


@dataclass(frozen=True)
class Event:
    run_id: str
    event: str
    phase: str
    training_iteration: int
    global_batch_id: int = 0
    eval_index: int = 0
    attempt_id: int = 0
    start: int = 0
    end: int = 0


def matches(trigger, event):
    name = trigger['event']
    if name == 'on_demand':
        return False
    if name != event.event and not (name == 'phase_end' and event.event == 'validation_end'):
        return False
    if trigger.get('phase', event.phase) != event.phase:
        return False
    if event.training_iteration < trigger.get('training_iteration_min', 0):
        return False
    return event.training_iteration % trigger.get('every_n_iterations', 1) == 0


def readiness_query(storage, event, expected_ranks, previous=()):
    """One statement: metadata consensus + filtered unique payload counts per rank.

    ``previous`` lists the steps of ``training_iteration.previous`` reads of a train
    iteration root. The root's metadata carries the first train step of the
    process that ran it. A referenced iteration from that step on ran in the same
    process and must be ready; missing metadata keeps the root pending. An
    earlier one must be ready only when it has iteration metadata; without it,
    it is not part of this run (the step before the first step after start or
    resume) and does not block. A referenced step that every rank reports as
    skipped by the training loop does not block either; it has no rows.
    """
    ranks = tuple(sorted(set(expected_ranks)))
    if not ranks or any(type(rank) is not int or rank < 0 for rank in ranks):
        raise ValueError('Expected producer ranks must be explicitly configured')
    from ..records.schema import SKIPPED_ITERATION_STATUS, TRAINING_ROW_COORDINATE_COLUMN_NAMES
    identity = ', '.join('p.' + quote(name) for name in TRAINING_ROW_COORDINATE_COLUMN_NAMES)
    selects = []
    for suffix in ('', '_scalar_float', '_scalar_int'):
        table = storage.table(storage.base_table + suffix)
        selects.append(f"SELECT * EXCEPT(value) FROM {table}" if suffix else f"SELECT * EXCEPT(dtype, shape, bytes) FROM {table}")
    payload = ' UNION ALL '.join(selects)
    iteration_table = storage.table(storage.base_table + '_iteration_metadata')
    params = dict(run=event.run_id, phase=event.phase, batch=event.global_batch_id, eval=event.eval_index, training=event.training_iteration, ranks=list(ranks))
    if event.event == 'iteration_end':
        batches = [event.global_batch_id]
        if event.phase == 'train':
            batches += sorted({event.global_batch_id - int(step) for step in previous})
        params.update(batches=batches, batch_set=tuple(batches), skipped=SKIPPED_ITERATION_STATUS)
        # All metadata is independent of insertion order. Rows of any status show
        # that an iteration ran in this run; only the advancing attempt is counted.
        # A rank's step is skipped only when all its rows for the step are skip
        # rows; a rank that reports both a skip and an attempt leaves it pending.
        sql = f'''WITH m AS (
            SELECT global_batch_id AS batch, producer_rank,
              countDistinctIf(tuple(attempt_id, expected_tensor_count), status=1) AS variants,
              anyIf(attempt_id, status=1) AS selected_attempt, anyIf(expected_tensor_count, status=1) AS expected,
              countIf(status=1) AS present, count() AS seen, countIf(status=%(skipped)s) AS skipped,
              maxIf(process_first_training_iteration_id, status=1) AS first_step
            FROM {iteration_table} WHERE model_id=%(run)s AND phase=%(phase)s AND global_batch_id IN %(batch_set)s
            AND eval_index=%(eval)s GROUP BY global_batch_id, producer_rank),
          payload AS ({payload}),
          counts AS (
            SELECT p.global_batch_id AS batch, p.producer_rank AS producer_rank, uniqExact(tuple({identity})) AS actual
            FROM payload p INNER JOIN m ON p.producer_rank=m.producer_rank AND p.global_batch_id=m.batch
            WHERE p.model_id=%(run)s AND p.phase=%(phase)s AND p.global_batch_id IN %(batch_set)s
            AND p.attempt_id=m.selected_attempt AND p.act_name != 'iteration_attempt_status'
            GROUP BY p.global_batch_id, p.producer_rank
          ), keys AS (SELECT arrayJoin(CAST(%(batches)s AS Array(Int64))) AS batch, arrayJoin(%(ranks)s) AS producer_rank),
          per_batch AS (
            SELECT k.batch AS batch, sum(m.seen) AS seen, any(m.selected_attempt) AS attempt_id,
              toUInt8(min(ifNull(m.skipped,0)>0 AND m.seen=m.skipped)) AS skipped,
              toUInt8(min(ifNull(m.present,0)>0 AND ifNull(m.skipped,0)=0 AND m.variants=1
                AND ifNull(c.actual,0)=m.expected) AND uniqExact(m.selected_attempt)=1) AS ready
            FROM keys k LEFT JOIN m ON k.batch=m.batch AND k.producer_rank=m.producer_rank
            LEFT JOIN counts c ON k.batch=c.batch AND k.producer_rank=c.producer_rank GROUP BY k.batch),
          root AS (SELECT max(first_step) AS first_step FROM m WHERE batch=%(batch)s)
          SELECT toUInt8(countIf(batch=%(batch)s AND ready=1)=1 AND countIf(batch!=%(batch)s AND ready=0
               AND skipped=0 AND (seen>0 OR (root.first_step>0 AND batch>=root.first_step)))=0) AS ready,
             anyIf(attempt_id, batch=%(batch)s) AS attempt_id, toInt64(%(batch)s) AS start, toInt64(%(batch)s)+1 AS end
          FROM per_batch CROSS JOIN root'''
        return sql, params
    phase_table = storage.table(storage.base_table + '_phase_metadata')
    # All metadata is independent of insertion order. Distinct attempts remain part
    # of identity, including at phase end; only duplicate delivery collapses. Reads
    # of the event select advancing attempts through iteration metadata, so the
    # range must also hold every attempt's metadata: per rank, their unique counts
    # sum to the phase count, as the producer accumulates it, and every batch of
    # the range has its final (advancing or aborted) attempt or was skipped,
    # which zero counts cannot show. Initial weight snapshots (attempt -1) are
    # not scheduled attempts and are not counted.
    sql = f'''WITH m AS (
        SELECT producer_rank, countDistinct(tuple(global_batch_id_start, global_batch_id_end, expected_tensor_count)) AS variants,
          any(expected_tensor_count) AS expected,
          any(global_batch_id_start) AS start, any(global_batch_id_end) AS end, count() AS present
        FROM {phase_table} WHERE model_id=%(run)s AND phase=%(phase)s AND eval_index=%(eval)s
        AND training_iteration_id=%(training)s AND boundary_type='exit' GROUP BY producer_rank),
      payload AS ({payload}),
      counts AS (
        SELECT p.producer_rank AS producer_rank, uniqExact(tuple({identity})) AS actual
        FROM payload p INNER JOIN m ON p.producer_rank=m.producer_rank
        WHERE p.model_id=%(run)s AND p.phase=%(phase)s
        AND p.global_batch_id>=m.start AND p.global_batch_id<m.end AND p.attempt_id>=0
        AND p.act_name != 'iteration_attempt_status' GROUP BY p.producer_rank
      ), attempts AS (
        SELECT producer_rank, sum(expected) AS expected, max(variants) AS variants,
          uniqExactIf(batch, terminal) AS batches FROM (
          SELECT i.producer_rank AS producer_rank, i.global_batch_id AS batch, any(i.expected_tensor_count) AS expected,
            countDistinct(tuple(i.status, i.expected_tensor_count)) AS variants, max(i.status!=0) AS terminal
          FROM {iteration_table} i INNER JOIN m ON i.producer_rank=m.producer_rank
          WHERE i.model_id=%(run)s AND i.phase=%(phase)s AND i.eval_index=%(eval)s
          AND i.global_batch_id>=m.start AND i.global_batch_id<m.end
          GROUP BY i.producer_rank, i.global_batch_id, i.attempt_id) GROUP BY producer_rank
      ), ranks AS (SELECT arrayJoin(%(ranks)s) AS producer_rank)
      SELECT toUInt8(count() > 0 AND min(ifNull(m.present,0)>0 AND m.variants=1 AND ifNull(c.actual,0)=m.expected
           AND ifNull(a.variants,0)<=1 AND ifNull(a.expected,0)=m.expected AND ifNull(a.batches,0)=m.end-m.start)
           AND uniqExact(tuple(m.start,m.end))=1) AS ready,
         toInt32(0) AS attempt_id, any(m.start) AS start, any(m.end) AS end
      FROM ranks r LEFT JOIN m ON r.producer_rank=m.producer_rank
      LEFT JOIN counts c ON r.producer_rank=c.producer_rank
      LEFT JOIN attempts a ON r.producer_rank=a.producer_rank'''
    return sql, params


class EventPoller:
    def __init__(self, storage, *, run_id, expected_ranks):
        self.storage = storage
        self.run_id = run_id
        self.expected_ranks = tuple(expected_ranks)

    def candidates(self):
        s = self.storage
        rows = s.client.execute(f'''SELECT DISTINCT phase, training_iteration_id, global_batch_id, eval_index
            FROM {s.table(s.base_table + '_iteration_metadata')}
            WHERE model_id=%(run)s AND status=1 ORDER BY training_iteration_id, phase, global_batch_id''', {'run':self.run_id})
        events = [Event(self.run_id, 'iteration_end', phase, training, batch, evaluation) for phase, training, batch, evaluation in rows]
        rows = s.client.execute(f'''SELECT DISTINCT phase, training_iteration_id, eval_index
            FROM {s.table(s.base_table + '_phase_metadata')}
            WHERE model_id=%(run)s AND boundary_type='exit' ORDER BY training_iteration_id, phase, eval_index''', {'run':self.run_id})
        events.extend(Event(self.run_id, 'validation_end' if phase == 'valid' else 'phase_end', phase, training, eval_index=evaluation) for phase, training, evaluation in rows)
        return events

    def ready(self, event, previous=()):
        query, params = readiness_query(self.storage, event, self.expected_ranks, previous)
        rows = self.storage.client.execute(query, params)
        if not rows or not rows[0][0]:
            return None
        _, attempt, start, end = rows[0]
        return replace(event, attempt_id=attempt, start=start, end=end)
