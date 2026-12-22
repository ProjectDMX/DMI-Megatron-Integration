"""CPU-only Signal worker. Root triggers provide recursive input readiness."""
import time
from .definition import sources
from .events import matches
from .storage import normalize_rows


def event_key(event):
    """The candidate fields that identify one root event of a run."""
    return (event.event, event.phase, int(event.training_iteration),
            int(event.global_batch_id), int(event.eval_index))


class SignalWorker:
    def __init__(self, registry, storage):
        self.registry = registry
        self.storage = storage
        # (signal_name, *event_key) per run, rebuilt from ClickHouse on first use.
        self._completed = {}

    def _completed_for(self, run_id):
        if run_id not in self._completed:
            self._completed[run_id] = self.storage.load_completed(run_id)
        return self._completed[run_id]

    def execute(self, name, event):
        root = self.registry.signals[name]
        if root.trigger['event'] == 'on_demand':
            raise ValueError('An on-demand Signal cannot be a root')
        if not matches(root.trigger, event):
            return None
        return self._execute_event([root], event)[name]

    def _execute_event(self, roots, event):
        """Run all roots of one event with one memo; publish outputs only if all succeed."""
        completed = self._completed_for(event.run_id)
        key = event_key(event)
        memo, writes, caches = {}, [], []
        def invoke(signal):
            if signal.name in memo:
                return memo[signal.name]
            cached = self.storage.load_cache(signal, event.run_id) if signal.cache_once else None
            if cached is not None:
                memo[signal.name] = cached
                return cached
            arguments = []
            for query in signal.inputs:
                virtuals = {}
                for source in sources(query):
                    if 'signal' in source:
                        producer, index = self.registry.outputs[source['signal']]
                        virtuals[source['signal']] = (producer.outputs[index], invoke(producer)[index])
                arguments.append(self.storage.read(query, event, virtuals))
            returned = signal.transform(*arguments, **signal.params)
            if not isinstance(returned, (tuple, list)) or len(returned) != len(signal.outputs):
                raise ValueError(f'{signal.name}: return one row collection per output mapping')
            results = tuple(normalize_rows(rows, output.columns) for rows, output in zip(returned, signal.outputs))
            if (signal.name,) + key not in completed:
                writes.extend((output, rows) for output, rows in zip(signal.outputs, results) if output.kind == 'table')
            if signal.cache_once:
                caches.append((signal, results))
            memo[signal.name] = results
            return results
        returned = {root.name: invoke(root) for root in roots}
        for output, rows in writes:
            self.storage.write(output, rows)
        for signal, results in caches:
            self.storage.save_cache(signal, event.run_id, results)
        new = [(name,) + key for name in memo if (name,) + key not in completed]
        self.storage.record_completed(event.run_id, new)
        completed.update(new)
        return returned

    def poll_once(self, poller):
        executed = []
        completed = self._completed_for(poller.run_id)
        for candidate in poller.candidates():
            key = event_key(candidate)
            pending = [s for s in self.registry.signals.values() if matches(s.trigger, candidate) and (s.name,) + key not in completed]
            if not pending:
                continue
            previous = frozenset().union(*(self.registry.previous[s.name] for s in pending))
            event = poller.ready(candidate, previous)
            if event is None:
                continue
            self._execute_event(pending, event)
            executed.extend((signal.name, event) for signal in pending)
        return executed

    def run(self, poller, *, interval=0.1, stop=None):
        if interval <= 0:
            raise ValueError('Polling interval must be positive')
        while stop is None or not stop.is_set():
            self.poll_once(poller)
            if stop is None:
                time.sleep(interval)
            else:
                stop.wait(interval)
