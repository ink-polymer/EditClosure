"""Lock the original 25 StateBench cells on a source-disjoint second roster."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.io import atomic_json, sha
from .datasets import STATEBENCH_REVISION
from .prepare_edit_closure_statebench_acceptance import COLUMNS, ROWS_PER_CELL, SAMPLING_KEY, available_shards, choose, prior_sources


RESULTS = Path(__file__).resolve().parent/'results'
FIRST = RESULTS/'edit_closure_factorized_route_20261124/statebench-acceptance-ids.json'
TYPED = RESULTS/'20261123_typed_update_comparison.json'
ORIGINAL = RESULTS/'full_reproduction_20261123/inputs'
SPEC_FILES = (ORIGINAL/'cross.jsonl', RESULTS/'edit_closure_20261124/new-formats.jsonl')
NATIVE_BUNDLES = tuple(ORIGINAL/f'{k}.jsonl' for k in ('4k', '16k', '32k'))
URL = f'https://huggingface.co/datasets/allenai/state-bench/resolve/{STATEBENCH_REVISION}/data/'


def read(path):
    return json.loads(path.read_bytes())


def old_sources():
    prior, files = prior_sources((*NATIVE_BUNDLES, *SPEC_FILES))
    first = read(FIRST)
    if first['release'] != STATEBENCH_REVISION or len(prior) != first['excluded_sources']:
        raise ValueError('The original public exclusion set changed')
    previous = {r['source'] for c in first['cells'] for r in c['samples']}
    if len(previous) != first['source_ids'] or previous & prior:
        raise ValueError('The first independent roster did not reproduce its own exclusion')
    typed = read(TYPED)
    if any(typed[k]['revision'] != STATEBENCH_REVISION for k in ('statebench', 'statebench_arithmetic')):
        raise ValueError('The earlier typed-input experiment uses a different release')
    for stage in ('statebench', 'statebench_arithmetic'):
        prior.update(r['pair'] for group in typed['symbolic_oracle'][stage].values() for r in group['rows'])
    # Also exclude every release-sourced case in the original matched train/dev/test manifests.
    manifests = (ORIGINAL/'shared.json', ORIGINAL/'shared_extended.json')
    for path in manifests:
        prior.update(r['source'] for rows in read(path)['splits'].values() for r in rows if r.get('source') is not None)
    return prior | previous, [*files, *({'name': p.name, 'sha256': sha(p)} for p in (FIRST, TYPED, *manifests))]


def make(args):
    excluded, provenance = old_sources()
    receipts = {}
    for path in args.downloads:
        receipt = read(path)
        if receipt['release'] != STATEBENCH_REVISION:
            raise ValueError('Expected the original fixed release')
        for r in receipt['shards']:
            name = r['file']
            if name in receipts or Path(name).name != name or not r['url'].startswith(URL) or not r['url'].endswith('.parquet'):
                raise ValueError(f'Unexpected download receipt for {name}')
            receipts[name] = r
    paths = SimpleNamespace(raw=args.shards, long=args.shards, syntax=args.shards, extra=args.shards)
    layout = list(available_shards(paths))
    observed = {p.name: p for _, _, matches in layout for p in matches}
    if observed.keys() != receipts.keys() or any(sha(p) != receipts[n]['sha256'] for n, p in observed.items()):
        raise ValueError('A public shard is missing or differs from its fixed download')
    cells = [choose(matches, group, family, excluded) for group, family, matches in layout]
    selected = {r['source'] for c in cells for r in c['samples']}
    if len(cells) != 25 or sum(len(c['samples']) for c in cells) != 500 or excluded & selected:
        raise ValueError('Missing cells or overlapping sources')
    return {'stage': 'statebench_second_independent_roster', 'release': STATEBENCH_REVISION,
            'source': sha(__file__), 'sampling': SAMPLING_KEY, 'rows_per_cell': ROWS_PER_CELL,
            'read_columns': COLUMNS, 'exclusions': provenance, 'excluded_sources': len(excluded),
            'source_ids': len(selected), 'shard_downloads': receipts, 'cells': cells}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--shards', type=Path, required=True)
    cli.add_argument('--downloads', type=Path, nargs='+', required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    report = make(args)
    atomic_json(args.output, report)
    print(len(report['cells']), 'cells', report['source_ids'], 'new sources', report['excluded_sources'], 'excluded', flush=True)
