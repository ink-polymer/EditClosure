"""Screen public flight-offer bindings on the frozen one-read training roster."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_sgd_offer_binding as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_flight_counts_replay as flight
from . import verify_sgd_restaurant_property as frozen


ROOT = artifact_path(__file__).parent
PARENT = ROOT/'sgd-restaurant-property'
SCENARIOS = tuple(frozen.gate.sgd_noise.SCENARIOS)
PEERS = frozen.native.updates.PEERS
CONTROLS = ('previous_closed_decoder', *PEERS)
EPS = 1e-12


def compile_frame(dialogue, prefix, expected, indices, old, composed, fixed, runtime, modes):
    study = frozen.study
    turn = prefix.turn
    visible = study.ORIG.SCAN.shared.masked(dialogue, turn)
    menu = expected['history']
    if menu != [[slot, stamp] for slot, (stamp, *_) in prefix.anchors]:
        raise ValueError(f'The frozen address menu differs at {expected["key"]}')
    claims = policy.proposals(visible, turn, menu)
    if claims != policy.proposals(dialogue, turn, menu):
        raise ValueError('An offer binding used hidden annotations or a future turn')
    record = {'key': expected['key'], 'history': menu, 'indices': indices, 'modes': {}}
    original = np.asarray(expected['scores'][study.BASE])
    if not any(claims[mode] for mode in modes):
        return record
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    protected = study.ORIG.previous.cue(composed, 'carrier') | study.ORIG.previous.cue(composed, 'preference')
    tables = {m: [] for m in modes if claims[m]}
    base = []
    for q, states in frozen.legal_tables(visible, prefix, fixed, runtime, menu):
        prior = np.asarray(old['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
        current = np.ravel_multi_index(states.T, dims)
        slot = menu[q][0]
        base.append(current)
        for mode, amended in tables.items():
            after = frozen.combined.closure.apply(prior, current, grid, slot, protected, claims[mode])
            changed = grid[after] != states
            if (changed[:, slot].any() or ((grid[after] != grid[prior]).sum(axis=1) > 2).any()
                    or not set(np.flatnonzero(changed.any(axis=0))) <= {e.slot for e in claims[mode]}):
                raise ValueError(f'An offer binding exceeded the frozen write budget at {expected["key"]}/{q}')
            amended.append(after)
    target, reads = study.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)

    def scores(branches):
        return np.asarray([study.ORIG.score(t, gold, v-2) for t, v in zip(branches, reads, strict=True)])

    np.testing.assert_array_equal(scores(base), original)
    for mode, branches in tables.items():
        amended = scores(branches)
        record['modes'][mode] = {'evidence': [e.source for e in claims[mode]],
            'conflicts': sum(target[e.slot] != e.value for e in claims[mode]),
            'affected_responses': sum(int(np.count_nonzero(a != b)) for a, b in zip(base, branches, strict=True)),
            'clean_address_regressions': int((amended[:, 0] < original[:, 0]).sum()),
            'before': original.tolist(), 'after': amended.tolist()}
    return record


def evaluate(data, part, runtime, fixed, rows, modes):
    study = frozen.study
    split, inputs, (_, original, composed) = study.SCOPE.read_input(part)
    pending = study.ORIG.indexed(rows)
    records = []
    _, frames = flight.stream(data, split)
    for dialogue, prefix in frames:
        key = (prefix.cluster, prefix.service, prefix.turn)
        row = pending.pop(key)
        indices = {'candidate': row['chosen'], **row['peers']}
        records.append(compile_frame(dialogue, prefix, row, indices, original[key], composed[key], fixed, runtime, modes))
    if pending:
        raise ValueError('The flight replay missed frozen samples')
    return records, inputs


def training_summary(records, mode):
    report = Counter()
    totals = Counter()
    for row in records:
        if mode not in row['modes']:
            continue
        data = row['modes'][mode]
        chosen = row['indices']['candidate']
        before = np.asarray(data['before'])
        after = np.asarray(data['after'])
        report.update(claims=len(data['evidence']), conflicts=data['conflicts'],
                      changed_responses=data['affected_responses'], all_address_clean_regressions=data['clean_address_regressions'])
        delta = after[chosen, 0]-before[chosen, 0]
        report.update(clean_repairs=int(delta > 0), clean_regressions=int(delta < 0))
        for condition in SCENARIOS:
            totals[condition] += float(frozen.study.ORIG.expect(after[chosen]-before[chosen], condition))
    return {'frames': len(records), **{k: report[k] for k in ('claims', 'conflicts', 'changed_responses',
           'all_address_clean_regressions', 'clean_repairs', 'clean_regressions')},
            'gain_pp': {k: 100.*totals[k]/len(records) for k in SCENARIOS}}


def development(data, runtime, fixed, selected, output):
    study = frozen.study
    manifest = study.AUDIT.read(PARENT/'summary.json')
    archive = PARENT/'development.jsonl.gz'
    if sha(archive) != manifest['development_trace']:
        raise ValueError('The archived combined decoder predictions changed')
    reference = study.SCOPE.parent.load(archive)
    ledger = study.ROOT/'development.jsonl.gz'
    lock = study.AUDIT.read(study.ROOT/'summary.json')
    if sha(ledger) != lock['development']:
        raise ValueError('The archived development address menu changed')
    old = [r for r in study.SCOPE.parent.load(ledger) if r['key'][1].startswith('Flights_')]
    for row in old:
        row['scores'][study.BASE] = row['scores'][runtime[study.BASE]['selected']]
    patches, inputs = evaluate(data, 'development', runtime, fixed, old, (selected,))
    changed = {tuple(r['key']): r for r in patches if selected in r['modes']}
    roles = ('candidate', *CONTROLS)
    for row in reference:
        scores = row['expectations']
        scores[CONTROLS[0]] = scores['candidate']
        if patch := changed.pop(tuple(row['key']), None):
            amendment = patch['modes'][selected]
            if row['address'] != patch['indices']['candidate'] or row['history'] != patch['history']:
                raise ValueError('The archived candidate read at a different address')
            for method, q in patch['indices'].items():
                if scores[method] != amendment['before'][q]:
                    raise ValueError('The archived comparison no longer uses the same input and read address')
                scores[method] = amendment['after'][q]
    if changed or len(reference) != 758:
        raise ValueError('The replay did not cover the old development roster')
    seen = set(study.AUDIT.read(study.AUDIT.INPUTS['calibrated'])['seen_services'])
    views = {'all': reference, 'unseen': [r for r in reference if r['key'][1] not in seen],
             'flights': [r for r in reference if r['key'][1].startswith('Flights_')]}
    family = manifest['family'] + len(views)*len(SCENARIOS)*len(CONTROLS)*len(policy.MODES)
    result = {}
    for name, rows in views.items():
        payoffs = np.asarray([[r['expectations'][method] for method in roles] for r in rows])
        result[name] = {k: frozen.gate.comparisons(rows, study.ORIG.expect(payoffs, k)[:, :, None],
            {'metrics': ['state'], 'controls': CONTROLS}, family)['state'] for k in SCENARIOS}
    atomic_json(output/'development.json', {'phase': 'archived_development', 'selected': selected,
        'source': sha(__file__), 'policy': sha(policy.__file__), 'inputs': inputs,
        'training_sha256': sha(output/'training.json'), 'baseline_sha256': sha(archive), 'read_budget': 1,
        'family': family, 'views': result, 'changes': patches})


def run(data, output):
    study = frozen.study
    runtime = frozen.gate.pinned_protocol(sgd_candidate=frozen.combined.MODE)['sgd_prediction']['quantity_revision']
    training = ROOT/'sgd-cabin-commitment'
    ledger = training/'flight-training.jsonl.gz'
    lock = study.AUDIT.read(training/'freeze.json')
    if sha(ledger) != lock['train_trace'] or lock['parent'] != runtime[study.BASE]['freeze']:
        raise ValueError('The original training traces changed')
    source = study.SCOPE.parent.load(ledger)
    if len(source) != 2239:
        raise ValueError('The frozen flight training roster changed')
    paths = frozen.native.INPUTS
    energy, joint, unary, decoder, calibrated = (study.AUDIT.read(paths[key]) for key in
        ('energy', 'joint', 'unary', 'decoder', 'calibrated'))
    posterior = (np.asarray(unary['fit']['weights']), [tuple(x) for x in joint['named_pairs']],
                 {k: np.asarray(x['weights']) for k, x in joint['fit']['uncertain'].items()})
    chooser = (calibrated['terms'], {k: np.asarray(calibrated['fit'][k]) for k in ('pooled', 'context', 'schema')},
               list(map(np.asarray, calibrated['ensemble'])))
    fixed = posterior, np.asarray(energy['fit'][1]['weights']), tuple(map(np.asarray, decoder['weights'])), chooser
    records, inputs = evaluate(data, 'training', runtime, fixed, source, policy.MODES)
    overall = {m: training_summary(records, m) for m in policy.MODES}
    services = sorted({r['key'][1] for r in records})
    by_service = {s: {m: training_summary([r for r in records if r['key'][1] == s], m) for m in policy.MODES}
                  for s in services}
    admitted = [m for m in policy.MODES if overall[m]['gain_pp']['iid25'] > EPS
                and not overall[m]['all_address_clean_regressions']
                and all(by_service[s][m]['gain_pp']['iid25'] >= -EPS for s in services)]
    selected = max(admitted, key=lambda m: overall[m]['gain_pp']['iid25'], default=None)
    output.mkdir()
    atomic_json(output/'training.json', {'phase': 'flight_training_proposal_screen', 'source': sha(__file__),
        'policy': sha(policy.__file__), 'inputs': inputs, 'parent': runtime[frozen.combined.MODE], 'baseline': sha(ledger),
        'selected': selected, 'read_budget': 1, 'admitted': admitted, 'overall': overall, 'services': by_service,
        'records': [r for r in records if r['modes']]})
    print('Flight training selection:', selected, overall, flush=True)
    if selected is not None:
        development(data, runtime, fixed, selected, output)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
