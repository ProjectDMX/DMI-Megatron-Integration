"""Structured ClickHouse queries, virtual external tables, and derived Signal rows."""
from collections.abc import Mapping
import re
from .definition import Row, identifier


def quote(name):
    return '.'.join('`' + identifier(part) + '`' for part in name.split('.'))


def column_type(value):
    if value in {'Tensor', 'String', 'Bool', 'Float32', 'Float64'} or re.fullmatch(r'U?Int(8|16|32|64)', str(value)):
        return value
    match = re.fullmatch(r'(Array|Nullable)\((.*)\)', str(value))
    if match and column_type(match[2]) != 'Tensor':
        return value
    raise ValueError(f'Unsupported Signal column type: {value!r}')


def physical_columns(columns):
    result = []
    for name, dtype in columns:
        identifier(name)
        column_type(dtype)
        if dtype == 'Tensor':
            result.extend([(name + '_dtype', 'String'), (name + '_shape', 'Array(Int64)'), (name + '_bytes', 'String')])
        else:
            result.append((name, dtype))
    if len({name for name, _ in result}) != len(result):
        raise ValueError('Tensor serialization column names collide')
    return result


def normalize_rows(rows, columns):
    names = [name for name, _ in columns]
    result = []
    for row in rows:
        if isinstance(row, Mapping):
            if set(row) != set(names):
                raise ValueError(f'Output row columns must be exactly {names}, got {list(row)}')
            result.append(Row((name, row[name]) for name in names))
        else:
            if len(row) != len(names):
                raise ValueError('Output row width disagrees with columns')
            result.append(Row(zip(names, row)))
    return result


def _wire_value(value):
    # External tables share strings_as_bytes with the SELECT response. Encoding
    # strings explicitly also preserves binary tensor columns without ambiguity.
    if isinstance(value, str):
        return value.encode('utf-8')
    if isinstance(value, (list, tuple)):
        return [_wire_value(item) for item in value]
    return value


def encode_rows(rows, columns):
    result = []
    for row in normalize_rows(rows, columns):
        cells = []
        for name, dtype in columns:
            value = row[name]
            if dtype == 'Tensor':
                import torch
                if not isinstance(value, torch.Tensor) or value.device.type != 'cpu':
                    raise ValueError('Storage transforms must return CPU tensors')
                value = value.detach().contiguous()
                cells.extend([str(value.dtype), list(value.shape), value.reshape(-1).view(torch.uint8).numpy().tobytes()])
            else:
                cells.append(value)
        result.append(tuple(_wire_value(cell) for cell in cells))
    return result


def decode_rows(data, columns):
    result = []
    names = [c[0] for c in columns]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate query result columns; use explicit select aliases")
    for values in data:
        row = Row(zip(names, values))
        # Support native captured dtype/shape/bytes and derived <name>_* fields.
        for name in list(names):
            if name == 'dtype' and {'shape', 'bytes'} <= set(names):
                stem, field = '', 'value'
            elif name.endswith('_dtype') and {name[:-6] + '_shape', name[:-6] + '_bytes'} <= set(names):
                stem, field = name[:-5], name[:-6]
            else:
                continue
            from ..records.reader import MegatronTrainingReader
            dtype = row[stem + 'dtype']
            shape = row[stem + 'shape']
            payload = row[stem + 'bytes']
            if not dtype:
                # The unmatched side of an outer join; stored tensors always have a dtype.
                tensor = None
            elif not payload:
                import torch
                tensor = torch.empty(shape, dtype=MegatronTrainingReader.bytes_to_torch_dtype(dtype))
            else:
                tensor = MegatronTrainingReader.torch_decode(dtype, shape, payload).clone()
            row[field] = tensor
            for suffix in ('dtype', 'shape', 'bytes'):
                del row[stem + suffix]
        def text(value):
            if isinstance(value, bytes):
                return value.decode('utf-8')
            if isinstance(value, list):
                return [text(item) for item in value]
            return value
        for name, value in list(row.items()):
            row[name] = text(value)
        result.append(row)
    return result


class ClickHouseStorage:
    def __init__(self, client, *, database='default', base_table='offload', num_layers=None):
        self.client = client
        self.database = identifier(database)
        self.base_table = identifier(base_table)
        self.num_layers = num_layers
        self._schemas = {}

    def table(self, name):
        return quote(self.database) + '.' + quote(identifier(name))

    def schema(self, name):
        if name not in self._schemas:
            rows = self.client.execute('DESCRIBE TABLE ' + self.table(name))
            self._schemas[name] = tuple((row[0], row[1]) for row in rows)
        return self._schemas[name]

    def create(self, name, columns):
        physical = physical_columns(columns)
        ddl = ', '.join(quote(n) + ' ' + t for n, t in physical)
        self.client.execute(f'CREATE TABLE IF NOT EXISTS {self.table(name)} ({ddl}) ENGINE=MergeTree ORDER BY tuple()')
        if tuple(self.schema(name)) != tuple(physical):
            raise ValueError(f'Schema mismatch for Signal table {name}')

    def write(self, output, rows):
        self.create(output.name, output.columns)
        self._insert(output.name, rows, output.columns)

    def _insert(self, name, rows, columns):
        data = encode_rows(rows, columns)
        if data:
            names = ', '.join(quote(n) for n, _ in physical_columns(columns))
            self.client.execute(f'INSERT INTO {self.table(name)} ({names}) VALUES', data, settings={'async_insert': 0})

    def compile_query(self, query, event, virtuals):
        params, external, aliases, inputs = {}, [], {}, []
        def bind(value):
            key = f'p{len(params)}'
            params[key] = value
            return f'%({key})s'
        def source_sql(source):
            name = source.get('table', source.get('signal'))
            alias = source.get('as', name)
            identifier(alias)
            if alias in aliases:
                raise ValueError(f'Duplicate query alias: {alias}')
            if 'table' in source:
                schema = self.schema(name)
                sql = self.table(name)
            else:
                output, rows = virtuals[name]
                schema = physical_columns(output.columns)
                temporary = f'_signal_input_{len(external)}'
                external.append({'name': temporary, 'structure': schema, 'data': encode_rows(rows, output.columns)})
                sql = quote(temporary)
            aliases[alias] = (source, {n for n, _ in schema})
            inputs.append((sql, alias))
        source_sql(query['from'])
        for join in query.get('joins', []):
            source_sql(join['from'])
        def selected(selection):
            field = selection['column'] if isinstance(selection, Mapping) else selection
            rename = selection.get('as') if isinstance(selection, Mapping) else None
            if isinstance(selection, Mapping) and set(selection) != {'column', 'as'}:
                raise ValueError('select mapping requires column and as')
            if field == '*':
                return ['*']
            if field.endswith('.*'):
                return [quote(field[:-2]) + '.*']
            parts = field.split('.')
            alias = parts[0] if len(parts) == 2 else None
            name = parts[-1]
            candidates = [(a, cols) for a, (_, cols) in aliases.items() if alias is None or a == alias]
            tensors = []
            for a, cols in candidates:
                prefix = '' if name == 'value' and {'dtype','shape','bytes'} <= cols else name + '_'
                if {prefix + x for x in ('dtype','shape','bytes')} <= cols:
                    tensors.append((a,prefix))
            if tensors:
                if len(tensors) != 1:
                    raise ValueError(f'Ambiguous tensor selection: {field}')
                a,prefix=tensors[0]
                target = (rename or name) + '_'
                return [quote(a + '.' + prefix + x) + ' AS ' + quote(target + x) for x in ('dtype','shape','bytes')]
            return [quote(field) + (' AS ' + quote(identifier(rename)) if rename else '')]
        conditions = []
        for name, value in query.get('where', {}).items():
            if isinstance(value, Mapping):
                for op, operand in value.items():
                    operators = {'eq': '=', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=', 'in': 'IN'}
                    if op not in operators:
                        raise ValueError(f'Unknown predicate: {op}')
                    conditions.append(quote(name) + ' ' + operators[op] + ' ' + bind(tuple(operand) if op == 'in' else operand))
            elif value is None:
                conditions.append(quote(name) + ' IS NULL')
            else:
                conditions.append(quote(name) + ' = ' + bind(value))
        scope = query.get('scope', {})
        def source_filters(source, columns):
            """Automatic run and scope filters of one input, applied before any join."""
            filters = []
            if 'model_id' in columns:
                filters.append(quote('model_id') + ' = ' + bind(event.run_id))
            elif 'run_id' in columns:
                filters.append(quote('run_id') + ' = ' + bind(event.run_id))
            if 'phase' in scope and 'phase' in columns:
                filters.append(quote('phase') + ' = ' + bind(scope['phase']))
            if 'layers' in scope and 'layer_no' in columns:
                layers = []
                for index in scope['layers']:
                    if index < 0:
                        if self.num_layers is None:
                            raise ValueError('Negative layer indices require num_layers')
                        index += self.num_layers
                    if index < 0 or (self.num_layers is not None and index >= self.num_layers):
                        raise ValueError('Layer index outside model')
                    layers.append(index)
                # Model-level rows (layer_no = -1) belong to no layer and are kept.
                filters.append('(' + quote('layer_no') + ' IN ' + bind(tuple(layers))
                               + ' OR ' + quote('layer_no') + ' = -1)')
            if scope.get('event') == 'current':
                if 'phase' in columns:
                    filters.append(quote('phase') + ' = ' + bind(event.phase))
                if 'global_batch_id' in columns:
                    if event.event == 'iteration_end':
                        filters.append(quote('global_batch_id') + ' = ' + bind(event.global_batch_id))
                        if 'attempt_id' in columns:
                            filters.append(quote('attempt_id') + ' = ' + bind(event.attempt_id))
                    else:
                        filters.extend([quote('global_batch_id') + ' >= ' + bind(event.start), quote('global_batch_id') + ' < ' + bind(event.end)])
                        if {'phase', 'global_batch_id', 'attempt_id', 'model_id'} <= columns:
                            # Advancing attempts only, as for iteration_end and training_iteration.
                            meta = self.table(self.base_table + '_iteration_metadata')
                            predicates = ['model_id = ' + bind(event.run_id), 'status = 1',
                                          'phase = ' + bind(event.phase),
                                          'global_batch_id >= ' + bind(event.start),
                                          'global_batch_id < ' + bind(event.end)]
                            keys = ('phase', 'global_batch_id', 'attempt_id')
                            filters.append('tuple(' + ', '.join(quote(k) for k in keys) + ') IN (SELECT '
                                           + ', '.join(quote(k) for k in keys) + ' FROM ' + meta
                                           + ' WHERE ' + ' AND '.join(predicates) + ')')
                elif 'training_iteration_id' in columns:
                    filters.append(quote('training_iteration_id') + ' = ' + bind(event.training_iteration))
                    if 'eval_index' in columns:
                        # Separate passes at one training iteration, such as the final validation.
                        filters.append(quote('eval_index') + ' = ' + bind(event.eval_index))
            if 'previous' in scope.get('training_iteration', {}):
                if event.event != 'iteration_end' or event.phase != 'train':
                    raise ValueError('training_iteration.previous needs a train iteration_end root')
                steps = scope['training_iteration']['previous']
                if 'training_iteration_id' in columns:
                    filters.append(quote('training_iteration_id') + ' = ' + bind(event.training_iteration - steps))
                    if source.get('table') == self.base_table + '_iteration_metadata':
                        # The advancing train attempt only, as for captured rows.
                        filters.extend([quote('phase') + " = 'train'", quote('status') + ' = 1'])
                elif {'phase', 'global_batch_id', 'model_id'} <= columns:
                    batch = event.global_batch_id - steps
                    filters.extend([quote('phase') + " = 'train'", quote('global_batch_id') + ' = ' + bind(batch)])
                    if 'attempt_id' in columns:
                        # The advancing attempt only; the initial snapshot (attempt -1) is not one.
                        meta = self.table(self.base_table + '_iteration_metadata')
                        filters.append(quote('attempt_id') + ' IN (SELECT attempt_id FROM ' + meta
                                       + ' WHERE model_id = ' + bind(event.run_id) + " AND status = 1 AND phase = 'train'"
                                       + ' AND global_batch_id = ' + bind(batch) + ')')
                else:
                    raise ValueError('training_iteration.previous needs iteration metadata or a training_iteration_id column')
                return filters
            if 'training_iteration' in scope:
                bounds = scope['training_iteration']
                if 'training_iteration_id' in columns:
                    target = quote('training_iteration_id')
                elif {'phase', 'global_batch_id', 'model_id'} <= columns:
                    # Validation IDs are phase-local. Resolve history via metadata
                    # inside this same SQL, without a correlated subquery.
                    meta = self.table(self.base_table + '_iteration_metadata')
                    predicates = ['model_id = ' + bind(event.run_id), 'status = 1']
                    for bound, op in [('through', '<='), ('from', '>=')]:
                        if bound in bounds:
                            predicates.append('training_iteration_id ' + op + ' ' + bind(bounds[bound]))
                    keys = ['phase', 'global_batch_id'] + (['attempt_id'] if 'attempt_id' in columns else [])
                    filters.append('tuple(' + ', '.join(quote(k) for k in keys) + ') IN (SELECT ' + ', '.join(quote(k) for k in keys) + ' FROM ' + meta + ' WHERE ' + ' AND '.join(predicates) + ')')
                    return filters
                else:
                    raise ValueError('training_iteration scope needs iteration metadata or a training_iteration_id column')
                for name, op in [('through', '<='), ('from', '>=')]:
                    if name in bounds:
                        filters.append(target + ' ' + op + ' ' + bind(bounds[name]))
            return filters
        def filtered(sql, alias):
            # Filtering each input before the join keeps the unmatched rows of
            # LEFT, RIGHT and FULL joins; explicit WHERE applies to the result.
            filters = source_filters(*aliases[alias])
            if filters:
                sql = '(SELECT * FROM ' + sql + ' WHERE ' + ' AND '.join(filters) + ')'
            return sql + ' AS ' + quote(alias)
        sql_from = filtered(*inputs[0])
        for join, source in zip(query.get('joins', []), inputs[1:]):
            kind = join.get('type', 'inner').upper()
            sql_from += f' {kind} JOIN ' + filtered(*source)
            if kind != 'CROSS':
                predicates = []
                for condition in join['on']:
                    if condition['op'] not in ('=', '!=', '<', '<=', '>', '>='):
                        raise ValueError('Unsupported join comparison')
                    predicates.append(f"{quote(condition['left'])} {condition['op']} {quote(condition['right'])}")
                sql_from += ' ON ' + ' AND '.join(predicates)
        sql = 'SELECT ' + ', '.join(expr for x in query.get('select', ['*']) for expr in selected(x)) + ' FROM ' + sql_from
        if conditions:
            sql += ' WHERE ' + ' AND '.join(conditions)
        if query.get('order_by'):
            sql += ' ORDER BY ' + ', '.join(quote(x) for x in query['order_by'])
        return sql, params, external

    def read(self, query, event, virtuals):
        sql, params, external = self.compile_query(query, event, virtuals)
        data, columns = self.client.execute(sql, params, external_tables=external, with_column_types=True, settings={'strings_as_bytes': True})
        return decode_rows(data, columns)

    def grafana_sql(self, output):
        if output.kind != 'table':
            raise ValueError('Grafana can query persisted outputs only')
        return 'SELECT ' + ', '.join(quote(n) for n, _ in physical_columns(output.columns)) + ' FROM ' + self.table(output.name)

    def _cache_marker(self):
        name = self.base_table + '_signal_cache_once_complete'
        self.create(name, (('run_id','String'), ('signal_name','String'), ('counts','Array(UInt64)')))
        return name

    def load_cache(self, signal, run_id):
        marker = self._cache_marker()
        key = {'run': run_id, 'signal': signal.name}
        rows = self.client.execute(f'SELECT counts FROM {self.table(marker)} WHERE run_id=%(run)s AND signal_name=%(signal)s', key)
        if not rows:
            return None
        counts = rows[-1][0]
        result = []
        if len(counts) != len(signal.outputs):
            raise ValueError('Cache output count mismatch')
        for output, count in zip(signal.outputs, counts):
            name = output.name + '_cache_once'
            self.create(name, (('run_id','String'), ('signal_name','String')) + output.columns)
            names = ', '.join(quote(n) for n, _ in physical_columns(output.columns))
            data, columns = self.client.execute(f'SELECT {names} FROM {self.table(name)} WHERE run_id=%(run)s AND signal_name=%(signal)s', key, with_column_types=True, settings={'strings_as_bytes': True})
            if len(data) != count:
                raise RuntimeError('Completed cache has inconsistent row count')
            result.append(decode_rows(data, columns))
        return tuple(result)

    _COMPLETE_COLUMNS = (('run_id', 'String'), ('signal_name', 'String'), ('event', 'String'),
                         ('phase', 'String'), ('training_iteration', 'Int64'),
                         ('global_batch_id', 'Int64'), ('eval_index', 'Int32'))

    def _complete_table(self):
        name = self.base_table + '_signal_complete'
        self.create(name, self._COMPLETE_COLUMNS)
        return name

    def load_completed(self, run_id):
        """(signal_name, event, phase, training_iteration, global_batch_id, eval_index) rows of a run."""
        rows = self.client.execute(
            'SELECT signal_name, event, phase, training_iteration, global_batch_id, eval_index FROM '
            f'{self.table(self._complete_table())} WHERE run_id=%(run)s', {'run': run_id})
        return {tuple(row) for row in rows}

    def record_completed(self, run_id, keys):
        names = [n for n, _ in self._COMPLETE_COLUMNS]
        rows = [dict(zip(names, (run_id,) + tuple(key))) for key in keys]
        self._insert(self._complete_table(), rows, self._COMPLETE_COLUMNS)

    def save_cache(self, signal, run_id, results):
        # A single worker owns a run. Completion is published only after all outputs,
        # including empty outputs. Clear remnants of any interrupted previous attempt.
        marker = self._cache_marker()
        for output, rows in zip(signal.outputs, results):
            name = output.name + '_cache_once'
            columns = (('run_id','String'), ('signal_name','String')) + output.columns
            self.create(name, columns)
            self.client.execute(f'ALTER TABLE {self.table(name)} DELETE WHERE run_id=%(run)s AND signal_name=%(signal)s', {'run':run_id,'signal':signal.name}, settings={'mutations_sync':2})
            self._insert(name, [dict(row, run_id=run_id, signal_name=signal.name) for row in rows], columns)
        self._insert(marker, [dict(run_id=run_id, signal_name=signal.name, counts=[len(x) for x in results])], (('run_id','String'),('signal_name','String'),('counts','Array(UInt64)')))
