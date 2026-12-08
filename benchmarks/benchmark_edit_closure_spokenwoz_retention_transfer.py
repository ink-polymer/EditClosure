"""Freeze the same-read retention policy and score the two disjoint reader cohorts."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_venue_guard as retention
from .benchmark_edit_closure_copy_rank import other_queries
from .edit_closure_crosswoz import public_frames
from .edit_closure_multiwoz_reader import text_bundle
from .edit_closure_spokenwoz import dialogue, fingerprint
from .edit_closure_spokenwoz_dev import DEV_RELEASE, check_input


reader, actions, switch = retention.reader, retention.actions, retention.switch
METHODS = (*actions.CONTROLS, 'action_split', 'lexical_closed', 'protected_rewrite')
COMPARE = tuple(m for m in METHODS if m != 'closed')
COUNTS = {'fit': (225, 1834), 'fresh': (110, 823), 'ranking': (59, 472)}


def check_partitions(partitions):
    for name, rows in partitions.items():
        ids = {row['dialogue'] for row in rows}
        hashes = {row['transcript'] for row in rows}
        if len(rows) != len(ids) or len(hashes) != len(rows) or (len(rows), sum(len(r['turns']) for r in rows)) != COUNTS[name]:
            raise ValueError(f'The fixed {name} partition changed or is internally duplicated')
    for (name, left), (other, right) in combinations(partitions.items(), 2):
        for key in ('dialogue', 'transcript'):
            if {r[key] for r in left} & {r[key] for r in right}:
                raise ValueError(f'The {name} and {other} partitions share a {key}')


def fit(paths, parser, partitions, split, development):
    items = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    expected = {(r['dialogue'], turn) for r in partitions['fit'] for turn in r['turns']}
    if len(items) != len(expected) or {v.key for v in items} != expected:
        raise ValueError('The full-split training frames changed')
    models, inner = actions.fit_actions(items, parser)
    fitted, legacy, pairs, names = switch.fit_reader(items, parser)
    path = paths.output/'model.joblib'
    with atomic_binary(path, replace=False) as stream:
        joblib.dump({'heads': models, 'fitted': fitted, 'legacy': legacy}, stream, compress=3)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(retention.__file__), 'action_source': sha(actions.__file__),
                         'development': sha(development), 'model': sha(path), 'parser': sha(reader.PARSER),
                         'split': sha(paths.split/'roster.json'), 'ranking': sha(paths.ranking/'roster.json'),
                         'ranking_freeze': sha(paths.ranking/'freeze.json'), 'train': partitions['fit'], 'inner': inner,
                         'training_pairs': pairs, 'learned_names': names, 'stage': 'previously_scored_disjoint_transfer',
                         'read_budget': 1, 'noise': .25, 'ci_family': reader.previous.FAMILY, 'cohorts': COUNTS,
                         'methods': METHODS})
    print('Frozen full-training checkpoint before opening held frames', sha(path), flush=True)
    return freeze, path


def ranking_frames(paths, parser, roster, expected_text):
    check_input(paths.spoken, DEV_RELEASE)
    archive = reader.read(paths.spoken)
    converted, acts = [], {}
    for r in roster:
        identity = r['dialogue'].removeprefix('spokenwoz:')
        log = archive[identity]['log']
        if fingerprint(turn['text'] for turn in log) != r['transcript']:
            raise ValueError('The archived transcript changed')
        raw, actions = dialogue(identity, log)
        if list(public_frames(raw, actions)) != r['turns']:
            raise ValueError('The original rank holdout address eligibility changed')
        converted.append(raw)
        acts[r['dialogue']] = actions
    del archive
    _, digest = text_bundle(converted)
    if digest != expected_text:
        raise ValueError('The MPNet input from the rank cohort changed')
    vectors = reader.embedding(paths.cache/'rank-reserve'/'dstc9-250.npz', digest, parser['weight_sha'])
    routes = parser['routes']
    return reader.frames(converted, acts, routes['vocab'], routes['places'], vectors, reader.frame_index(roster))


def evaluate(raw, parser, model):
    frame, activity, requests, words, _ = retention.study.prepare(raw, *model['fitted'], parser)
    choices = other_queries(frame)
    addresses = dict(zip(actions.CONTROLS, (choices[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')), strict=True))
    prefix = retention.decision.public_evidence(raw, words)
    scores, plans, cached = {}, {}, {}
    for method, q in addresses.items():
        local = method in ('independent', 'same_read_independent')
        if q not in raw.fields or q[1] >= raw.turn.timestamp:
            raise ValueError('The transfer policy selected an illegal history field')
        key = q, local
        if key not in cached:
            cached[key] = retention.replay(frame, q, parser['trust'], prefix, model['legacy'], model['heads'], activity, requests, local)
        outcomes, decisions = cached[key]
        scores[method], plans[method] = outcomes[3], decisions[3]
        if method == 'closed':
            for label, offset in (('action_split', 1), ('lexical_closed', 0), ('protected_rewrite', 4)):
                scores[label], plans[label] = outcomes[offset], decisions[offset]
    return {'key': raw.key, 'active': sum('' not in v for v in raw.turn.reference), 'fields': raw.fields,
            'reads': addresses, 'plans': plans, 'scores': scores}


def summarize(rows):
    panels = {}
    for group, screen in actions.lex.SLICES.items():
        selected = [r for r in rows if screen(r['active'])]
        scores = {m: np.asarray([r['scores'][m] for r in selected]) for m in METHODS}
        diffs = np.column_stack([scores['closed']-scores[m] for m in COMPARE])
        diffs[np.abs(diffs) < 1e-12] = 0.
        units, totals = reader.previous.independent_units([r['key'] for r in selected], diffs)
        paired = reader.previous.intervals(units, totals)
        events = Counter((int(r['scores']['action_split'][1]), int(r['scores']['closed'][1])) for r in selected)
        panels[group] = {'frames': len(selected), 'dialogues': len(units),
                         'percent': {m: (100*x.mean(axis=0)).tolist() for m, x in scores.items()},
                         'paired_pp': dict(zip(COMPARE, paired.tolist(), strict=True)),
                         'clean_repairs': events[0, 1], 'clean_regressions': events[1, 0],
                         'clean_changed_plans': sum(r['plans']['action_split'] != r['plans']['closed'] for r in selected)}
    return panels


def run(paths):
    dev = paths.development/'freeze.json'
    split = reader.read(paths.split/'roster.json')
    lock = reader.read(dev)
    rank_file = paths.ranking/'roster.json'
    rank, rank_freeze = reader.read(rank_file), reader.read(paths.ranking/'freeze.json')
    parent = sha(paths.split/'roster.json')
    if (lock['source'] != sha(retention.__file__) or lock['split'] != parent or rank['parent'] != parent
            or rank_freeze['roster'] != sha(rank_file) or rank_freeze['read_budget'] != 1 or rank_freeze['rate'] != .25
            or lock['read_budget'] != 1 or lock['noise'] != .25):
        raise ValueError('The fixed inputs and read protocol do not match the released policy')
    partitions = {'fit': split['cohorts']['fit'], 'fresh': split['cohorts']['fresh'], 'ranking': rank['dialogues']}
    check_partitions(partitions)
    parser = joblib.load(reader.PARSER)
    paths.output.mkdir()
    freeze, checkpoint = fit(paths, parser, partitions, split, dev)
    model = joblib.load(checkpoint)
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': ranking_frames(paths, parser, partitions['ranking'], rank_freeze['text_sha'])}
    grouped, all_rows = {}, []
    for cohort, frames in data.items():
        rows = [evaluate(frame, parser, model) for frame in frames]
        expected = {(r['dialogue'], t) for r in partitions[cohort] for t in r['turns']}
        if len(rows) != len(expected) or {r['key'] for r in rows} != expected:
            raise ValueError('The scored transfer rows differ from the archived roster')
        grouped[cohort] = summarize(rows)
        atomic_json(paths.output/f'{cohort}.json', {'freeze': sha(freeze), 'records': rows})
        all_rows.extend(rows)
        print('Scored', cohort, len(rows), 'previously archived frames', flush=True)
    grouped['pooled'] = summarize(all_rows)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'records': len(all_rows), 'cohorts': grouped})
    print({k: p['full']['paired_pp']['action_split'][0] for k, p in grouped.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('split', 'cache', 'development', 'ranking', 'spoken', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    run(cli.parse_args())
