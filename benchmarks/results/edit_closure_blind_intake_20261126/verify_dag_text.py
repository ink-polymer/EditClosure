"""Audit a raw-program DAG updater learned from the original sampled query labels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import random

import torch

from benchmarks import edit_closure_dag_text as candidate
from benchmarks.edit_closure_formal_preflight import HISTORY, extract_archives
from experiments.audit import read_audited_evaluations
from experiments.data import Program, apply_edit, context_text, digest, edit_text, evaluate, sample_case
from experiments.io import atomic_json, read_frozen_run, sha
from experiments.run import evaluation_case_seed, sample_queries, validate_teacher_items


CELLS = ('id', 'structure', 'size', 'joint')


def supervised(root, config, data, seed):
    """Reproduce the two updater sampling RNGs, then pass only the queried values."""
    train = config['train']
    if config['protocol'] != 'new_only' or train['horizon'] != 1:
        raise ValueError('Expected the original new-value, single-transition training protocol')
    rng = random.Random(seed+500)
    entries = data['splits']['train']
    cases = [sample_case(entry, rng, 1, config['protocol'])
             for entry in entries for _ in range(config['data']['examples_per_program'])]
    teacher = root/f'seed_{seed}/teacher_cache.pt'
    cached = torch.load(teacher, map_location='cpu', weights_only=True)
    validate_teacher_items(cached['items'], cases, config)

    public, targets = [], []
    for case, item in zip(cases, cached['items'], strict=True):
        e, = case['edits']
        public.append((context_text(case['program'], case['initial']), edit_text(e['index'], e['new'])))
        targets.append(item['truth'])
    sampler = random.Random(seed+1000)
    examples = []
    for _ in range(train['update_steps']):
        for i in sampler.choices(range(len(cases)), k=train['update_batch']):
            before, after = targets[i]
            queries = sample_queries(after, before, len(before), train['queries'], sampler)
            examples.append((*public[i], [(q, after[q]) for q in queries]))
    operators = sorted({op for c in cases for op, _ in c['program'].rules})
    fit = candidate.learn(examples, operators)
    receipt = json.loads((root/f'seed_{seed}/preserve_align/complete.json').read_bytes())
    if (fit['query_labels'] != receipt['query_supervision_events'] or len(examples) != receipt['training_transitions']
            or cached['identity'] != receipt['teacher_identity']):
        raise ValueError('The replay does not match the original updater supervision receipt')
    return {**fit, 'transitions': len(examples), 'training_programs': len(entries), 'sampled_examples_sha256': digest(examples),
            'teacher_cache': sha(teacher), 'matched_checkpoint': receipt['best_checkpoint_sha256']}


def trace(config, entry, schedule, fit, horizons):
    key = evaluation_case_seed(config, entry, schedule)
    case = sample_case(entry, random.Random(key), max(horizons), config['protocol'], schedule)
    graph, roots = case['program'], case['initial']
    public = context_text(graph, roots)
    edits = [(r['index'], r['new']) for r in case['edits']]
    predictions, work = candidate.execute(public, [edit_text(a, v) for a, v in edits], fit['table'])
    labels = [tuple(evaluate(graph, roots))]
    changes = 0
    for (a, v), used in zip(edits, work, strict=True):
        if roots[a] == v and used:
            raise ValueError('A no-op edit invoked a learned gate')
        changes += int(roots[a] != v)
        roots = apply_edit(roots, a, v)
        labels.append(tuple(evaluate(graph, roots)))
    hits = [a == b for a, b in zip(predictions, labels, strict=True)]
    return {'program_id': entry['id'], 'schedule': schedule, 'seed_case': key, 'nodes': graph.n,
            'terminal_exact': {str(h): hits[h] for h in horizons}, 'whole_exact': all(hits),
            'initial_exact': hits[0], 'gate_calls': sum(work), 'full_recompute_calls': len(edits)*len(graph.rules),
            'changed_recompute_calls': changes*len(graph.rules), 'edit_count': len(edits),
            'predictions': [''.join(map(str, v)) for v in predictions], 'labels': [''.join(map(str, v)) for v in labels]}


def exact_interval(cluster, sample_width, family):
    """Exact percentile interval of the paired cluster bootstrap for equal cluster sizes."""
    choices = Counter(cluster)
    sampled = Counter({0: 1})
    for _ in cluster:
        next_counts = Counter()
        for total, n in sampled.items():
            for value, m in choices.items():
                next_counts[total+value] += n*m
        sampled = next_counts
    scale = 100./(len(cluster)*sample_width)
    total = len(cluster)**len(cluster)

    def quantile(q):
        cumulative = 0
        for value, count in sorted(sampled.items()):
            cumulative += count
            if cumulative*q.denominator >= q.numerator*total:
                return value*scale
        raise ValueError('Incomplete bootstrap distribution')

    tail = Fraction(1, 40*family)
    return [sum(cluster)*scale, quantile(tail), quantile(1-tail)]


def paired(rows, evidence, config):
    methods = {payload['method']: {(r['program_id'], r['schedule'], r['horizon']): r['whole_state_exact']
                                   for r in payload['records']} for payload, _ in evidence.values()}
    horizons = config['evaluation']['horizons']
    schedules = config['evaluation']['schedules']
    expected = {(r['program_id'], r['schedule'], h) for r in rows for h in horizons}
    if any(expected != m.keys() for m in methods.values()):
        raise ValueError('The archived comparator changed the original paired cases')
    controls = sorted(set(methods)-{'symbolic'})
    family = len(CELLS)*len(horizons)*len(controls)
    comparisons = []
    for cell in CELLS:
        parts = [r for r in rows if r['cell'] == cell]
        for h in horizons:
            for name in controls:
                delta = defaultdict(list)
                for row in parts:
                    d = int(row['terminal_exact'][str(h)])-int(methods[name][row['program_id'], row['schedule'], h])
                    delta[row['program_id']].append(d)
                if not all(len(d) == len(schedules) for d in delta.values()):
                    raise ValueError('The paired program clusters have different schedules')
                values = [d for ds in delta.values() for d in ds]
                comparisons.append({'cell': cell, 'horizon': h, 'control': name, 'rows': len(parts), 'sources': len(delta),
                                    'pp': exact_interval([sum(d) for d in delta.values()], len(schedules), family),
                                    'improved': values.count(1), 'regressed': values.count(-1)})
    if not all(methods['symbolic'].values()):
        raise ValueError('The original exact reference changed')
    total = {str(h): {m: sum(p[r['program_id'], r['schedule'], h] for r in rows) for m, p in methods.items()}
             for h in horizons}
    return {'family': family, 'comparisons': comparisons, 'original_terminal_exact': total,
            'matches_exact_reference': sum(r['whole_exact'] for r in rows)}


def run(out):
    torch.set_num_threads(2)
    out.mkdir()
    with TemporaryDirectory(prefix='editclosure-dag-text-') as temp:
        scratch = Path(temp)
        extract_archives(HISTORY/'gpu', scratch, ('encoders.tar.gz', 'dag.tar.gz'), 'refined')
        root = scratch/'refined'
        _, config, data, _ = read_frozen_run(root)
        seed, = config['seeds']
        fit = supervised(root, config, data, seed)
        lock = out/'freeze.json'
        atomic_json(lock, {'source': sha(__file__), 'solver': sha(candidate.__file__), 'data': data['sha256'],
                           'config': sha(root/'config.json'), 'seed': seed, 'fit': fit, 'one_transition': True})
        print('frozen local gates', len(fit['table']), 'supervision', fit['grounded_labels'], '/', fit['query_labels'], flush=True)
        horizons, schedules = config['evaluation']['horizons'], config['evaluation']['schedules']
        development = [trace(config, e, s, fit, horizons) for e in data['splits']['validation'] for s in schedules]
        atomic_json(out/'development.json', {'freeze': sha(lock), 'stage': 'original_development', 'records': development})
        print('development whole exact', sum(r['whole_exact'] for r in development), '/', len(development), flush=True)
        audit, _, files = read_audited_evaluations(root)
        if not audit['complete'] or not audit['strict_one_transition']:
            raise ValueError('Original DAG cohort is not a complete paired archive')
        old = [{**trace(config, e, s, fit, horizons), 'cell': cell}
               for cell in CELLS for e in data['splits'][cell] for s in schedules]
        comparison = paired(old, files, config)
        atomic_json(out/'archived.json', {'stage': 'archived_diagnostic_only', 'freeze': sha(lock), **comparison,
                                         'original_evaluation_sha256': {p: s for p, (_, s) in files.items()}, 'records': old})
        print('archived whole exact', sum(r['whole_exact'] for r in old), '/', len(old), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args().output)
