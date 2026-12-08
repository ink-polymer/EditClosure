"""Load pinned public data for the typed-edit evaluation."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import re

from .updaters import ADD, COPY, SET


STATEBENCH_REVISION = 'ceb0bbf5e992d2012432a82ef28a76c44ce908ef'
CICM_REVISION = '3e91e5073e9d19008d17dfd13cf0bc2d81ce811c'
CICM_SHA256 = 'bceb34eedff413c6df2c89f01336c1d7fe74089ee634186b4fb350b629b7756d'
STATEBENCH_GROUPS = ('r-trivial', 'aperiodic', 'periodic')
ASSIGNMENT = re.compile(r'\b([A-Za-z_][A-Za-z_0-9]*)\s*<-\s*(?:(\d+)|\(\s*\1\s*\+\s*(\d+)\s*\)\s+mod\s+100)\s*;')


@dataclass(frozen=True)
class Trace:
    case_id: str
    paired_id: str
    group: str
    slots: int
    edits: tuple
    query: tuple
    expected: tuple


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def execute_trace(trace, modulus):
    state = [None] * trace.slots
    for kind, target, arg in trace.edits:
        if not 0 <= target < len(state):
            raise ValueError('Target outside the trace register set')
        if kind == COPY:
            if not 0 <= arg < len(state) or state[arg] is None:
                raise ValueError('Copy before source initialization')
            new = state[arg]
        elif kind == ADD:
            if state[target] is None or not 0 <= arg < modulus:
                raise ValueError('Invalid modular increment')
            new = (state[target] + arg) % modulus
        elif kind == SET and 0 <= arg < modulus:
            new = arg
        else:
            raise ValueError('Unknown edit or invalid constant')
        state[target] = new
    return tuple(state[i] for i in trace.query)


def load_statebench(directory):
    import pyarrow.parquet as pq

    hashes = {}
    pairs = defaultdict(dict)
    columns = ['example_id', 'source_example_id', 'complexity', 'num_variables',
               'num_values', 'operations', 'query', 'final_state']
    for path in sorted(directory.glob('*.parquet')):
        hashes[path.name] = file_digest(path)
        table = pq.read_table(path, columns=columns)
        for row in table.to_pylist():
            if row['complexity'] not in STATEBENCH_GROUPS or len(row['operations']) > 1024:
                continue
            if row['num_values'] != 100:
                raise ValueError('This protocol uses StateBench with a 100-value vocabulary')
            group = pairs[row['source_example_id']]
            if row['complexity'] in group:
                raise ValueError('Duplicate StateBench pair member')
            group[row['complexity']] = row
    selected = []
    for source, variants in sorted(pairs.items()):
        if set(variants) != set(STATEBENCH_GROUPS):
            continue
        for name, row in sorted(variants.items()):
            slots = row['num_variables'] + 1  # Includes StateBench's temporary register.
            edits = []
            for event in row['operations']:
                if event['op'] == 'constant':
                    edits.append((SET, event['target'], event['value']))
                elif event['op'] == 'variable':
                    edits.append((COPY, event['target'], event['source']))
                else:
                    raise ValueError(f'Unexpected edit in StateBench {name}')
            trace = Trace(row['example_id'], source, name, slots, tuple(edits),
                          tuple(row['query']), tuple(row['final_state']))
            if execute_trace(trace, 100) != trace.expected:
                raise ValueError(f'StateBench labels disagree with executable updates: {trace.case_id}')
            selected.append(trace)
    if not selected:
        raise ValueError('No complete StateBench pairs in the supplied shards')
    return selected, {'revision': STATEBENCH_REVISION, 'files_sha256': hashes,
                      'paired_sources': len(selected) // len(STATEBENCH_GROUPS),
                      'selection': 'all full three-way pairs of at most 1024 operations in the pinned shards',
                      'input': 'canonical typed operations'}


def load_cicm(path):
    if file_digest(path) != CICM_SHA256:
        raise ValueError('CICM data does not match the pinned release')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    slots = sorted({mention['slot'] for row in rows for mention in row['value_mentions']})
    values = sorted({mention['value'] for row in rows for mention in row['value_mentions']})
    traces = []
    recent_correct = 0
    for row in rows:
        mentions = sorted(row['value_mentions'], key=lambda m: (m['message_index'], m['char_start']))
        query = slots.index(row['slot'])
        edits = tuple((SET, slots.index(m['slot']), values.index(m['value']))
                      for m in mentions if m['mention_kind'] == 'binding_update')
        label = (values.index(row['current_value']),)
        group = row['factorial_cell']['same_slot_stale_distance_bin']
        trace = Trace(row['id'], row['id'], group, len(slots), edits, (query,), label)
        if execute_trace(trace, 100) != label:
            raise ValueError(f'CICM gold binding events disagree with the released label: {row["id"]}')
        recent = next(m['value'] for m in reversed(mentions) if m['slot'] == row['slot'])
        recent_correct += recent == row['current_value']
        traces.append(trace)
    return traces, {'revision': CICM_REVISION, 'sha256': CICM_SHA256,
                    'input': 'gold binding-event annotations; no text extraction evaluated',
                    'mention_recency_correct': recent_correct, 'episodes': len(rows)}


def load_statebench_arithmetic(directory):
    import pyarrow.parquet as pq

    columns = ['example_id', 'source_example_id', 'prefix', 'num_values', 'num_assignments',
               'surface_variables', 'final_state']
    traces = []
    seen = set()
    hashes = {}
    for path in sorted(directory.glob('*.parquet')):
        hashes[path.name] = file_digest(path)
        for row in pq.read_table(path, columns=columns).to_pylist():
            if row['num_assignments'] > 1024:
                continue
            if row['num_values'] != 100:
                raise ValueError('Expected arithmetic modulo 100')
            ids = {name: i for i, name in enumerate(row['surface_variables'])}
            source = row['source_example_id']
            if source in seen:
                continue
            prefix = re.sub(r'//[^\n]*', '', row['prefix'])
            edits = tuple((SET, ids[target], int(value)) if value else (ADD, ids[target], int(delta))
                          for target, value, delta in ASSIGNMENT.findall(prefix))
            if len(edits) != row['num_assignments'] or len(edits) != prefix.count('<-'):
                raise ValueError(f'Arithmetic assignment parsing disagrees with the release: {row["example_id"]}')
            trace = Trace(row['example_id'], source, 'solvable', len(ids), edits,
                          tuple(range(len(ids))), tuple(row['final_state']))
            if execute_trace(trace, 100) != trace.expected:
                raise ValueError(f'Arithmetic execution disagrees with the release: {trace.case_id}')
            traces.append(trace)
            seen.add(source)
    if not traces:
        raise ValueError('No rendered StateBench arithmetic cases')
    return traces, {'revision': STATEBENCH_REVISION, 'files_sha256': hashes,
                    'input': 'public integer-code grammar; delta values parsed from input text',
                    'selection': 'unique sources of at most 1024 operations in two 4K shards'}
