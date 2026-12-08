"""Select independent StateBench raw formats and build a public-template verifier."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .datasets import STATEBENCH_REVISION
from .raw_statebench_data import IGNORED, NAMES, NO_EDIT, VALUES, RawCase, exact_execute
from .updaters import ADD, COPY, SET


FORMATS = ('spreadsheet-cells-modular', 'status-lights')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def template_pattern(text, domains):
    fields = set()
    pieces = []
    for part in re.split(r'(\$[A-Za-z_]+)', text):
        if not part.startswith('$'):
            pieces.append(re.escape(part))
            continue
        name = part[1:]
        if name in fields:
            pieces.append(f'(?P={name})')
        else:
            fields.add(name)
            pieces.append(f'(?P<{name}>{domains[name]})')
    return re.compile(''.join(pieces))


@dataclass
class FormatSpec:
    spec: dict

    def __post_init__(self):
        vocab = self.spec['vocabulary']
        self.names = tuple(vocab['variables']) + (vocab['temporary_variable'],)
        self.values = tuple(map(str, vocab['values']))
        if len(self.names) != len(NAMES) or len(self.values) != VALUES:
            raise ValueError('Unexpected public vocabulary width')
        self.address = dict(zip(self.names, range(len(self.names)), strict=True))
        self.value = dict(zip(self.values, range(len(self.values)), strict=True))
        entity = '|'.join(map(re.escape, sorted(self.names, key=len, reverse=True)))
        literals = '|'.join(map(re.escape, sorted(self.values, key=len, reverse=True)))
        domains = {'target': entity, 'source': entity, 'variable': entity, 'value': literals,
                   'delta': r'\d+', 'modulus': r'\d+', 'filler_index': r'\d+', 'filler_dots': r'\.+'}
        t = self.spec['templates']
        self.rules = tuple((kind, template_pattern(t[key], domains)) for kind, key in
                           ((SET, 'assign_constant'), (COPY, 'assign_reference'), (ADD, 'assign_increment')) if key in t)
        self.ignored = tuple(template_pattern(t[key], domains) for key in
                             ('task_description', 'answer_prompt', 'filler_easy', 'filler_medium', 'filler_hard') if key in t)
        self.labels = template_pattern(t['state_assertion'], domains)
        self.entity_pattern = re.compile(r'(?<!\w)(' + entity + r')(?!\w)')
        self.value_pattern = re.compile(r'(?<!\w)(' + literals + r')(?!\w)')

    def edit(self, frame):
        for kind, pattern in self.rules:
            match = pattern.fullmatch(frame)
            if match is None:
                continue
            x = match.groupdict()
            value = (self.value[x['value']] if kind == SET else self.address[x['source']]
                     if kind == COPY else int(x['delta']))
            if kind == ADD and (not 0 <= value < VALUES or int(x['modulus']) != VALUES):
                raise ValueError('Unexpected public modulus or increment')
            return kind, self.address[x['target']], value
        if any(p.fullmatch(frame) for p in self.ignored):
            return NO_EDIT
        raise ValueError(f'Unknown {self.spec["name"]} frame {frame[:180]!r}')

    def aliases(self, frame):
        frame = self.entity_pattern.sub(lambda m: NAMES[self.address[m[1]]], frame)
        return self.value_pattern.sub(lambda m: str(self.value[m[1]]), frame)

    def parse(self, row):
        # The release uses both newlines and runs of space-separated sentences.
        frames = tuple(m.group().strip() for line in row['prefix'].splitlines()
                       for m in re.finditer(r'[^.]+(?:\.+|$)|\.+',line) if m.group().strip())
        edits = tuple(self.edit(frame) for frame in frames)
        labels = {NAMES[self.address[m['variable']]]: self.value[m['value']]
                  for m in self.labels.finditer(row['completion'])}
        if (len(labels) != len(list(self.labels.finditer(row['completion'])))
                or self.labels.sub('', row['completion']).strip()
                or exact_execute(edits) != labels
                or sum(e[0] != IGNORED for e in edits) != row['num_assignments']):
            raise ValueError(f'Public answer or assignment count mismatch for {row["example_id"]}')
        return RawCase(row['example_id'], row['source_example_id'], row['complexity'], row['prefix'], frames, labels, edits)


def integer_edit(edit):
    kind, target, operand = edit
    name = NAMES[target]
    if kind == COPY:
        return f'{name} <- {NAMES[operand]};'
    if kind == ADD:
        return f'{name} <- ({name} + {operand}) mod 100;'
    if kind == SET:
        return f'{name} <- {operand};'
    raise ValueError('Only executable edits have a canonical statement')


def prepare(args):
    import pyarrow.parquet as pq
    import yaml

    excluded = {json.loads(line)['source_example_id'] for p in args.exclude for line in p.read_bytes().splitlines()[1:]}
    specs = {}
    hashes = {}
    selected = []
    for name in args.formats:
        p = args.specs/(name+'.yaml')
        hashes[p.name] = digest(p)
        specs[name] = yaml.safe_load(p.read_text())
        spec = FormatSpec(specs[name])
        families = ('aperiodic', 'periodic', 'r-trivial')
        if 'assign_increment' in specs[name]['templates']:
            families += ('solvable',)
        for family in families:
            rows = {}
            files = sorted(args.directory.glob(f'{name}--{family}--*.parquet'))
            if not files:
                raise ValueError(f'Missing official shards for {name} {family}')
            for path in files:
                hashes[path.name] = digest(path)
                cols = ['example_id', 'source_example_id', 'formatter', 'complexity', 'prefix', 'completion', 'num_assignments']
                for row in pq.read_table(path, columns=cols).to_pylist():
                    if row['formatter'] != name or row['complexity'] != family:
                        raise ValueError('Unexpected release metadata')
                    source_id = row['source_example_id']
                    if source_id not in excluded:
                        if source_id in rows:
                            raise ValueError(f'Duplicate official source {source_id} for {name} {family}')
                        rows[source_id] = row
            if len(rows) < args.per_family:
                raise ValueError(f'Only {len(rows)} disjoint sources for {name} {family}')
            for _, row in sorted(rows.items())[:args.per_family]:
                spec.parse(row)
                selected.append(row)
    metadata = {'revision': STATEBENCH_REVISION, 'formats': specs, 'origin_sha256': hashes,
                'excluded_sha256': [digest(p) for p in args.exclude], 'per_family': args.per_family}
    with args.output.open('x') as f:
        f.write(json.dumps(metadata)+'\n')
        for row in selected:
            f.write(json.dumps(row)+'\n')
    print({'rows': len(selected), 'source_ids': len({r['source_example_id'] for r in selected}),
           'sha256': digest(args.output)}, flush=True)


def read_bundle(path):
    rows = path.read_bytes().splitlines()
    meta = json.loads(rows[0])
    if meta['revision'] != STATEBENCH_REVISION:
        raise ValueError('Unexpected dataset revision')
    specs = {name: FormatSpec(value) for name, value in meta['formats'].items()}
    all_cases = {name: [] for name in specs}
    for line in rows[1:]:
        entry = json.loads(line)
        name = entry['formatter']
        all_cases[name].append(specs[name].parse(entry))
    return meta, specs, all_cases


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--specs', type=Path, required=True)
    p.add_argument('--exclude', type=Path, nargs='+', required=True)
    p.add_argument('--per-family', type=int, default=24)
    p.add_argument('--formats', nargs='+', default=FORMATS,
                   choices=(*FORMATS, 'cube-painting', 'people-in-rooms'))
    p.add_argument('--output', type=Path, required=True)
    prepare(p.parse_args())
