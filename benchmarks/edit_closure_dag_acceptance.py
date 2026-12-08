"""Freeze an independent DAG screening roster with the original generator."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
import random

from experiments.data import Program, build_data, context_text, edit_text, generate_program, sample_case
from experiments.io import atomic_json, sha
from experiments.run import evaluation_case_seed


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT/'experiments/configs/formal.json'
ENCODERS = ROOT/'benchmarks/results/full_reproduction_20261123/gpu/encoders.tar.gz'
SEED = 20261127
CELLS = ('id', 'structure', 'size', 'joint')
COUNT = 8


def collect_ids(data):
    return {Program.from_dict(r['program']).template_hash() for rows in data['splits'].values() for r in rows}


def exclude(formal):
    with TemporaryDirectory(prefix='editclosure-original-dag-') as directory:
        original = build_data(formal, Path(directory)/'data.json')
    seen = collect_ids(original)
    with open_tar(ENCODERS, 'r:gz') as snapshot:
        archives = [m for m in snapshot if m.isfile() and Path(m.name).name == 'data.json']
        if 'refined/data.json' not in {m.name for m in archives}:
            raise ValueError('The archived DAG dataset is missing')
        for m in archives:
            with snapshot.extractfile(m) as f:
                seen.update(collect_ids(json.load(f)))
    published = {}
    for root in ('experiments/runs', 'server_snapshots', 'releases', 'code_review'):
        for path in sorted((ROOT/root).rglob('data.json')):
            bundle = json.loads(path.read_bytes())
            if not isinstance(bundle, dict) or bundle.get('split_unit') != original['split_unit']:
                continue
            seen.update(collect_ids(bundle))
            published[str(path.relative_to(ROOT))] = sha(path)
    return seen, {'formal_dataset': original['sha256'], 'encoder_archive': sha(ENCODERS), 'workspace_data': published}


def generate_roster(formal, old_ids):
    rng = random.Random(SEED)
    seen = set(old_ids)
    settings = formal['data']
    groups = {}
    for cell in CELLS:
        sizes = settings['test_sizes' if cell in ('size', 'joint') else 'train_sizes']
        rows = []
        for _ in range(10000):
            family = 'diamonds' if cell in ('structure', 'joint') else rng.choice(('chains', 'fanout'))
            graph = generate_program(rng, rng.choice(sizes), settings['roots'], family)
            key = graph.template_hash()
            if key in seen:
                continue
            seen.add(key)
            rows.append({'id': key, 'program': graph.public(), 'internal_diamond': graph.has_internal_diamond()})
            if len(rows) == COUNT:
                break
        if len(rows) != COUNT:
            raise ValueError(f'Insufficient disjoint templates in {cell}')
        groups[cell] = rows
    return groups


def freeze(output):
    formal = json.loads(FORMAL.read_bytes())
    ids, sources = exclude(formal)
    groups = generate_roster(formal, ids)
    sampling = {**formal, 'data_seed': SEED}
    eval_cfg = formal['evaluation']
    cases = []
    for group, entries in groups.items():
        for entry in entries:
            for schedule in eval_cfg['schedules']:
                seed = evaluation_case_seed(sampling, entry, schedule)
                case = sample_case(entry, random.Random(seed), max(eval_cfg['horizons']), formal['protocol'], schedule)
                cases.append({'group': group, 'program_id': entry['id'], 'schedule': schedule, 'seed': seed,
                              'initial_prompt': context_text(case['program'], case['initial']),
                              'edit_prompts': [edit_text(x['index'], x['new']) for x in case['edits']]})
    atomic_json(output, {'stage': 'dag_screening_roster', 'formal': sha(FORMAL), 'source': sha(__file__),
                         'data_source': sha(ROOT/'experiments/data.py'), 'sources': sources, 'excluded_ids': len(ids),
                         'generator_seed': SEED, 'protocol': formal['protocol'], 'horizons': eval_cfg['horizons'],
                         'schedules': eval_cfg['schedules'], 'entries': groups, 'cases': cases})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args().output)
