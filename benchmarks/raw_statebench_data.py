"""Read original StateBench programs and expose separate reference-only labels."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .datasets import STATEBENCH_REVISION
from .updaters import ADD, COPY, SET


NAMES = tuple('abcdefghijklmnop') + ('TMP',)
SLOTS = len(NAMES)
VALUES = 100
IGNORED = 3
NO_EDIT = (IGNORED, 0, 0)
ATOM = r'[A-Za-z][A-Za-z0-9_]*'
ASSIGN = re.compile(rf'({ATOM})\s*<-\s*(?:(\d+)|({ATOM})|\(\s*\1\s*\+\s*(\d+)\s*\)\s+mod\s+100)\s*;')
OUTPUT = re.compile(rf'({ATOM})\s*\?=\s*(\d+)\s*;')


@dataclass(frozen=True)
class RawCase:
    case_id: str
    source_id: str
    family: str
    text: str
    frames: tuple[str, ...]
    expected: dict[str, int]
    reference_edits: tuple[tuple[int, int, int], ...]


def frame_text(text):
    """Find framing boundaries only. Preserve all nonempty source statements and comments."""
    frames = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('//'):
            frames.append(line)
        else:
            frames.extend(match.group().strip() for match in re.finditer(r'[^;]+(?:;|$)', line)
                          if match.group().strip())
    return tuple(frames)


def exact_grammar(frame):
    if frame.startswith('//'):
        return NO_EDIT
    match = ASSIGN.fullmatch(frame)
    if not match:
        if '<-' in frame:
            raise ValueError(f'Unrecognized assignment syntax: {frame!r}')
        return NO_EDIT
    destination, value, source, delta = match.groups()
    target = NAMES.index(destination)
    if value is not None:
        kind, arg = SET, int(value)
    elif source is not None:
        kind, arg = COPY, NAMES.index(source)
    else:
        kind, arg = ADD, int(delta)
    if kind != COPY and not 0 <= arg < VALUES:
        raise ValueError('Value outside StateBench register vocabulary')
    return kind, target, arg


def exact_execute(edits):
    values = {}
    for kind, target, arg in edits:
        if kind == SET:
            values[target] = arg
        elif kind == COPY:
            values[target] = values[arg]
        elif kind == ADD:
            values[target] = (values[target] + arg) % VALUES
    return {NAMES[index]: value for index, value in values.items()}


def parse_case(row):
    fields = OUTPUT.findall(row['completion'])
    labels = {name: int(value) for name, value in fields}
    if (len(fields) != len(labels) or not labels
            or OUTPUT.sub('', row['completion']).strip()):
        raise ValueError('Invalid published StateBench completion')
    frames = frame_text(row['prefix'])
    edits = tuple(map(exact_grammar, frames))
    if sum(e[0] != IGNORED for e in edits) != row['num_assignments']:
        raise ValueError('Assignment count differs from the StateBench release')
    if exact_execute(edits) != labels:
        raise ValueError('Raw reference execution disagrees with StateBench final state')
    return RawCase(row['example_id'], row['source_example_id'], row['complexity'],
                   row['prefix'], frames, labels, edits)


def load_raw_cases(path):
    payload = path.read_bytes()
    metadata = json.loads(payload.splitlines()[0])
    if metadata['revision'] != STATEBENCH_REVISION:
        raise ValueError('Unpinned StateBench release')
    cases = [parse_case(json.loads(line)) for line in payload.splitlines()[1:]]
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError('Empty or duplicate raw benchmark samples')
    return cases, {**metadata, 'bundle_sha256': sha256(payload).hexdigest()}


def prepare_bundle(directory, destination):
    import pyarrow.parquet as pq

    columns = ['example_id', 'source_example_id', 'complexity', 'prefix',
               'completion', 'num_assignments']
    rows = {}
    hashes = {}
    families = ('aperiodic', 'periodic', 'r-trivial', 'solvable')
    for family in families:
        for shard in ('00000', '00003'):
            path = directory / f'{family}-{shard}.parquet'
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            for row in pq.read_table(path, columns=columns).to_pylist():
                if row['complexity'] != family:
                    raise ValueError('Unexpected family in input shard')
                source = row['source_example_id']
                matched = rows.setdefault(source, {})
                if family in matched:
                    raise ValueError('Duplicate trace family for a source')
                matched[family] = row
    selected = [row for _, variants in sorted(rows.items()) if set(variants) == set(families)
                for _, row in sorted(variants.items())]
    if not selected:
        raise ValueError('No matched four-way raw StateBench cases')
    cases = [parse_case(row) for row in selected]
    metadata = {'revision': STATEBENCH_REVISION, 'shards_sha256': hashes,
                'paired_sources': len(cases) // len(families),
                'selection': 'four-way intersection of fixed integer-code-modular 4K shards 0 and 3'}
    with destination.open('x') as stream:
        stream.write(json.dumps(metadata) + '\n')
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return metadata


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_bundle(args.directory, args.destination)))
