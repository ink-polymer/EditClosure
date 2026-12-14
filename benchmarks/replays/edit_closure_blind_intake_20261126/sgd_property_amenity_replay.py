"""Replay closed house-search attribute updates using the original address menu."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_property_amenities as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_property_update_replay as previous
from .sgd_missing_state_witnesses import legal_tables


study, gate, BASE = previous.study, previous.gate, previous.BASE
MODES = policy.MODES


def replay(data, part, rows, fixed, runtime):
    split, _, (_, originals, composed) = study.SCOPE.read_input(part)
    release, _, fingerprint = study.AUDIT.RANK.read_split(data/split)
    frozen = study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])
    if fingerprint != frozen['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original SGD release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    pending = {tuple(r['key']): r for r in rows if previous.homes(r)}
    margin = runtime['quantity_receipt_route']['margin']
    for r in rows:
        r['scores'].update(dict.fromkeys(MODES, r['scores'][BASE]))
        r['addresses'].update(dict.fromkeys(MODES, r['chosen']))
    stream = study.AUDIT.CAL.shared.previous.frame_rows([d for d in release if d.service.startswith('Homes_')],
                                                       reader, calibration)
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        facts = policy.evidence(visible, prefix.turn)
        if not any(facts):
            continue
        if facts != policy.evidence(dialogue, prefix.turn):
            raise ValueError(f'A property attribute used hidden data: {key}')
        history = row['history']
        dims = tuple(map(len, dialogue.domains))
        grid = state_grid(dims)
        native = list(legal_tables(visible, prefix, fixed, runtime, history))
        orig = [np.asarray(originals[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR]) for q, _ in native]
        base = [np.ravel_multi_index(t.T, dims) for _, t in native]
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        variants = policy.responses(dialogue.domains, grid, history, orig, base, protected, row['chosen'],
                                    facts, prefix.turn, margin)
        for name, (tables, q) in variants.items():
            if not 0 <= q < len(history):
                raise ValueError(f'An illegal read address was selected: {key}/{name}')
            for o, current, new, (paid, _) in zip(orig, base, tables, history, strict=True):
                modified = grid[new] != grid[current]
                if (modified[:, paid].any() or (modified.sum(axis=1) > 1).any()
                        or ((grid[o] != grid[new]).sum(axis=1) > 2).any()
                        or not set(np.flatnonzero(modified.any(axis=0))) <= (set(facts[0]) | set(facts[1]))):
                    raise ValueError(f'Search attribute update exceeded closure: {key}/{name}')
        truth, factual = study.AUDIT.RANK.factual(dialogue, prefix)
        target = np.ravel_multi_index(truth, dims)
        before = [study.ORIG.score(t, target, v-2) for t, v in zip(base, factual, strict=True)]
        if before != row['scores'][BASE]:
            raise ValueError(f'Original scores changed: {key}')
        row['amenity_evidence'] = {name: [[dialogue.slots[i], v, truth[i]] for i, v in items.items()]
                                   for name, items in zip(('required', 'inquiry'), facts, strict=True)}
        for name, (tables, q) in variants.items():
            row['scores'][name] = [study.ORIG.score(t, target, v-2) for t, v in zip(tables, factual, strict=True)]
            row['addresses'][name] = q
    if pending:
        raise ValueError('The original property frames were omitted')


def compare(rows, mode, family):
    controls = (BASE, *study.ORIG.PEERS, 'fixed_search_and_query')
    scores = {}
    for scenario in study.SCOPE.SCENARIOS:
        points = np.column_stack([
            previous.values(rows, mode, scenario), previous.values(rows, BASE, scenario),
            *(study.booking.values(rows, mode, scenario, peer) for peer in study.ORIG.PEERS),
            previous.values(rows, MODES[-2], scenario),
        ])[:, :, None]
        scores[scenario] = gate.comparisons(rows, points, {'metrics': ['state'], 'controls': controls}, family)['state']
    return scores


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    source = study.ROOT.with_name('sgd-property-update')
    lock, ledger = source/'freeze.json', source/'property-training.jsonl.gz'
    prior = study.AUDIT.read(lock)
    if (prior['source'] != sha(previous.__file__) or prior['base'] != runtime[BASE]['freeze']
            or prior['training_trace'] != sha(ledger)):
        raise ValueError('The original property score artifact changed')
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    train = study.SCOPE.parent.load(ledger)
    if len(train) != 896 or not all(previous.homes(r) for r in train):
        raise ValueError('The prior training scope changed')
    replay(data, 'training', train, fixed, runtime)
    stats = {m: previous.effects(train, m) for m in MODES}
    admitted = [m for m, s in stats.items() if s['iid25']['gain_pp'] > study.SCOPE.EPS
                and not s['all_address_clean_regressions']
                and all(not s[n]['regressions'] for n in study.SCOPE.SCENARIOS)]
    selected = max(admitted, key=lambda m: stats[m]['iid25']['gain_pp'], default=BASE)
    print('training', selected, {m: (s['clean'], s['iid25'], s['all_address_clean_regressions'], s['changed_addresses'])
                                  for m, s in stats.items()}, flush=True)
    output.mkdir()
    trace = output/'training.jsonl.gz'
    study.ORIG.dump(trace, train)
    manifest = output/'freeze.json'
    atomic_json(manifest, {'stage': 'property_amenity_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                           'parent': sha(lock), 'trace': sha(trace), 'read_budget': 1, 'selected': selected,
                           'admitted': admitted, 'training': stats})

    report = study.AUDIT.read(source/'summary.json')
    before = source/'development.jsonl.gz'
    if report['freeze'] != sha(lock) or report['trace'] != sha(before):
        raise ValueError('The original development archive changed')
    dev = study.SCOPE.parent.load(before)
    if len(dev) != 758 or sum(previous.homes(r) for r in dev) != 151:
        raise ValueError('The archived development scope changed')
    replay(data, 'development', dev, fixed, runtime)
    seen = set(cuts['seen_services'])
    views = {'all': dev, 'property': [r for r in dev if previous.homes(r)],
             'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = report['family']+len(views)*len(MODES)*len(study.SCOPE.SCENARIOS)*(len(study.CONTROLS)+1)
    result = {g: {m: {'effects': previous.effects(batch, m), 'comparisons': compare(batch, m, family)} for m in MODES}
              for g, batch in views.items()}
    trace = output/'development.jsonl.gz'
    study.ORIG.dump(trace, dev)
    atomic_json(output/'summary.json', {'stage': 'property_amenity_archived_development', 'freeze': sha(manifest),
                                        'trace': sha(trace), 'family': family, 'views': result})
    print('development', {g: {m: (s['effects']['clean']['gain_pp'], s['effects']['iid25']['gain_pp'],
                                  s['effects']['changed_addresses']) for m, s in results.items()}
                          for g, results in result.items()}, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    options = p.parse_args()
    run(options.data, options.output)
