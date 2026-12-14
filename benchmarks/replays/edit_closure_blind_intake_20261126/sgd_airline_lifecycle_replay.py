"""Screen retained flight selections without changing the history reader or legal menus."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_airline_lifecycle as policy
from experiments.io import atomic_json, sha
from . import sgd_airline_choice_replay as earlier
from . import sgd_bank_account_roles_replay as base
from .verify_sgd_bank_account_roles import score


BASE, FLIGHT, JOINT = base.BASE, base.FLIGHT, base.JOINT
WIRE = dict(zip(policy.MODES, earlier.MODES[:len(policy.MODES)], strict=True))
DIAGNOSTIC = 'linked_fill'


def replay(data, phase, configuration, recap, archive):
    runtime, selection, *_ = configuration
    if phase == 'training':
        _, reader, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
        subset, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
        folds = {svc: i for i, f in enumerate(cuts['folds']) for svc in f['services']}

        def incoming():
            for d, p in BASE.REPLAY.parent.inputs.stream(data, subset):
                key = p.cluster, p.service, p.turn
                yield key, d, p, [[i, m[0]] for i, m in p.anchors], folds[key[1]]

        def anchor(key, visible, public, history):
            before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR])
                      for i in range(len(history))]
            guard = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier') |
                     BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
            return before, guard

        masked = BASE.STUDY.ORIG.SCAN.shared.masked
    else:
        roster, documents, assets = BASE.carrier.native.menu(data)
        if roster.keys() != archive.keys() or assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
            raise ValueError('The archived flight release or roster changed')
        models = BASE.NATIVE.load_models(data)
        reader = models.request

        def incoming():
            pending = {k: {'history': r['addresses']} for k, r in roster.items() if k[1].startswith('Flights_')}
            docs = [d for d in documents if d.service.startswith('Flights_')]
            for frame, _, _, p, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(docs, pending, models.reader, models.calibration):
                yield frame.key, d, p, roster[frame.key]['addresses'], None
            if pending:
                raise ValueError('The archived development flight roster was not exhausted')

        def anchor(key, visible, public, history):
            plan, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, reader, None)
            if plan['history'] != history:
                raise ValueError(f'The original one-read plan changed at {key}')
            all_addresses = dict(enumerate(range(len(history))))
            tables, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': all_addresses}, public.turn)
            before = [np.asarray(tables[i][runtime['unread_mode']]) for i in all_addresses]
            return before, plan['carrier'] | plan['preference']

        masked = BASE.NATIVE.witness.shared.previous.masked

    pending = {key for key in archive if key[1].startswith('Flights_')}
    for key, dialogue, prefix, menu, fold in incoming():
        if not key[1].startswith('Flights_'):
            continue
        pending.remove(key)
        old = archive[key]
        if (old['history'], old['fold']) != (menu, fold):
            raise ValueError(f'The archived legal menu or service fold changed at {key}')
        visible = masked(dialogue, prefix.turn)
        claims = policy.proposals(visible, prefix.turn, menu)
        if claims != policy.proposals(dialogue, prefix.turn, menu):
            raise ValueError(f'An airline claim accessed a hidden value at {key}')
        q, original = old['picks']['chosen'], old['payoffs'][base.FROZEN]
        row = {'key': key, 'fold': fold, 'history': menu, 'incumbent': q, 'prior': original,
               'claims': {}, 'pick': dict.fromkeys(policy.MODES, q), 'payoffs': dict.fromkeys(policy.MODES, original)}
        if any(claims.values()):
            public = replace(prefix, fields=(), reference=())
            before, protected = anchor(key, visible, public, menu)
            grid = BASE.state_grid(tuple(map(len, visible.domains)))
            facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap)
            modes = dict.fromkeys(earlier.MODES, ()) | {wire: claims[mode] for mode, wire in WIRE.items()}
            previous = earlier.prior_row(old, menu)
            responses = earlier.branches(visible, public, runtime, reader, selection, grid, before, protected, facts, previous, modes)
            truth, reads = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
            earlier.score(previous, responses, modes, truth, reads)
            row['payoffs'] = {mode: previous['payoffs'][wire] for mode, wire in WIRE.items()}
            row['claims'] = {mode: previous['claims'][wire] for mode, wire in WIRE.items() if wire in previous['claims']}
        yield row
    if pending:
        raise ValueError('Some archived flight frames were omitted')


def summarize(rows):
    return {mode: {**base.effects(rows, mode),
                   'claims': sum(mode in r['claims'] for r in rows),
                   'unsupported_claims': sum(mode in r['claims'] and not r['claims'][mode]['matches_reference'] for r in rows)}
            for mode in policy.MODES}


def compare_flights(rows, archive, mode, parent, family):
    path = base.SOURCE/'paired.jsonl.gz'
    if sha(path) != parent['paired']:
        raise ValueError('The frozen control score ledger changed')
    blocks = list(BASE.carrier.load(path))
    if tuple(b['channel'] for b in blocks) != base.CHANNELS:
        raise ValueError('The frozen control score ledger does not cover every noise law')
    family += sum(1 + len(b['controls']) + len(b.get('official_controls', ())) for b in blocks)
    keys = [tuple(r['key']) for r in rows]
    results = {}
    for block in blocks:
        channel = block['channel']
        prior = {tuple(item['key']): item['points'] for item in block['scores']}
        official = {tuple(item['key']): item['points'][1:] for item in block.get('official_scores', ())}
        names = [base.FROZEN, *block['controls'], *block.get('official_controls', ())]
        if prior.keys() != archive.keys() or (official and official.keys() != prior.keys()):
            raise ValueError('One of the original controls changed its development denominator')
        points = []
        for key, row in zip(keys, rows, strict=True):
            previous = float(score(row['prior'][row['incumbent']], channel))
            if abs(previous-prior[key][0]) > 1e-12:
                raise ValueError('Archived carrier score differs from the original control')
            panels = row['payoffs'][mode]
            updated = float(score(panels[row['pick'][mode]], channel))
            peers = [float(score(panels[archive[key]['picks'][name]], channel)) if name in JOINT.SAME_DECODER else value
                     for name, value in zip(block['controls'], prior[key][1:], strict=True)]
            points.append([updated, previous, *peers, *official.get(key, ())])
        results[channel] = BASE.carrier.native.contrast(keys, points, names, family)
    return family, results


def run(data, output):
    reference = base.SOURCE/'development.json'
    parent = FLIGHT.READ(reference)
    original = FLIGHT.READ(base.SOURCE/'freeze.json')
    if parent['freeze'] != sha(base.SOURCE/'freeze.json') or original['read_budget'] != 1 or original['selected'] != base.FROZEN:
        raise ValueError('The frozen baseline changed')
    configuration = JOINT.route.load_configuration()
    recap = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    archive = base.load_archive('training', parent)
    train = list(replay(data, 'training', configuration, recap, archive))
    stats = summarize(train)
    folds = [summarize(view) if (view := [r for r in train if r['fold'] == i]) else {} for i in range(4)]
    eps = base.parent.replay.EPS
    admitted = [m for m, s in stats.items() if s['clean_repairs'] and not (s['clean_regressions'] or
                s['all_address_clean_regressions']) and s['gain_pp']['iid25'] > eps and all(
                v >= -eps for v in s['gain_pp'].values()) and all(not f or f[m]['gain_pp']['iid25'] >= -eps for f in folds)]
    chosen = max(admitted, key=lambda m: stats[m]['gain_pp']['iid25'], default=None)
    lock, trace = output/'freeze.json', output/'training.jsonl.gz'
    FLIGHT.DUMP(trace, train)
    atomic_json(lock, {'stage': 'flight_lifecycle_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                      'parent': parent['freeze'], 'parent_report': sha(reference), 'original_frames': len(archive),
                      'trace': sha(trace), 'read_budget': 1, 'stats': stats, 'folds': folds, 'admitted': admitted, 'selected': chosen})
    print('Training:', chosen, {m: (s['claims'], s['unsupported_claims'], s['clean_repairs'], s['all_address_clean_regressions'],
                                  s['gain_pp']['iid25']) for m, s in stats.items()}, flush=True)
    archive = base.load_archive('development', parent)
    dev = list(replay(data, 'development', configuration, recap, archive))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, dev)
    mode = chosen or DIAGNOSTIC
    family, results = compare_flights(dev, archive, mode, parent, parent['family'])
    stats = summarize(dev)
    atomic_json(output/'development.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(lock), 'trace': sha(trace),
               'selected_by_training': chosen, 'report_mode': mode, 'family': family, 'controls_source': parent['paired'],
               'comparisons': results, 'stats': stats})
    print('Development:', {m: (s['claims'], s['unsupported_claims'], s['clean_repairs'], s['clean_regressions'], s['gain_pp']['iid25'])
                           for m, s in stats.items()}, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    run(**vars(p.parse_args()))
