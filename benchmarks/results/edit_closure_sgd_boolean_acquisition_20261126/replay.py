"""Test acquisition with the locked Boolean decoder on the original SGD protocol."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_boolean_acquisition as policy
from benchmarks.edit_closure_sgd_conditioned_selection import supported_states
from benchmarks.results.edit_closure_sgd_boolean_evidence_20261126 import replay as parent
from experiments.io import atomic_json, sha


AUDIT, SCAN, PRIOR = parent.AUDIT, parent.SCAN, parent.PRIOR
RATE, MARGIN, EPS = parent.RATE, parent.MARGIN, parent.EPS
TRANSPORT = parent.parent
PREVIOUS = Path(parent.__file__).parent/'run'
INCUMBENT, LOCKED = 'incumbent', 'locked_selection'
BOUNDS = ('all_addresses', 'nominated_addresses', 'protected_addresses')
PEERS = parent.READOUT_PEERS


def public(visible, prefix, frozen, addresses):
    _, states, incumbent_tables, q, history, _ = PRIOR.public(visible, prefix, frozen, addresses)
    _, scope = PRIOR.parent.scopes(visible, prefix.turn, states)
    claims = parent.evidence.trace(visible, prefix.turn)
    mapping = policy.edit_map(states, scope, claims, prefix.turn)
    tables = [mapping[tab] for tab in incumbent_tables]
    recap = PRIOR.PRIOR.confirmed.prior.recap_guard
    supports = [recap.expand_support(visible, i, t, AUDIT.evidence.historical_masks(visible, i, t, prefix.turn)[-1])
                for i, t in history]
    menus = tuple(AUDIT.budget.decode.branches(visible, prefix, *frozen[:2]))
    joint = menus[0].prior
    assert all(np.array_equal(m.states, states) for m in menus)
    forecast = []
    for m, support, table in zip(menus, supports, tables, strict=True):
        laws = TRANSPORT.forecasts(m.noisy_joint/m.prior, support, joint)
        forecast.append(policy.expectation(laws, table, mapping))
    supported = tuple(supported_states(t, s, scope) for t, s in zip(tables, supports, strict=True))
    pushed = np.bincount(mapping, weights=joint, minlength=len(states))
    return states, incumbent_tables, tables, q, history, np.stack(forecast), supported, joint, pushed


def frame(dialogue, prefix, frozen, archive, baseline, probe, weight):
    visible = SCAN.shared.masked(dialogue, prefix.turn)
    inputs = None if archive is None else archive['addresses']
    data = public(visible, prefix, frozen, inputs)
    states, old_tables, tables, q, history, forecast, supported, p, ordered = data
    if probe:
        blank = replace(dialogue, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                              for t in dialogue.turns))
        masked = public(SCAN.shared.masked(blank, prefix.turn), prefix, frozen, inputs)
        assert masked[3:5] == data[3:5] and masked[6] == supported
        for x, y in zip((*masked[2], masked[5], *masked[7:]), (*tables, forecast, p, ordered), strict=True):
            np.testing.assert_array_equal(x, y)
    # All acquisition quantities above use the prefix without logged values or target.
    if weight is not None:
        choices, allowed = policy.select(forecast, q, supported, weight, MARGIN)
    else:
        choices, allowed = {}, []
    target, observed, _ = PRIOR.factual(dialogue, prefix, states, old_tables)
    original = np.asarray([PRIOR.PRIOR.effective_score(t, target, y) for t, y in zip(old_tables, observed, strict=True)])
    payoff = np.asarray([PRIOR.PRIOR.effective_score(t, target, y) for t, y in zip(tables, observed, strict=True)])
    key = [prefix.cluster, prefix.service, prefix.turn]
    assert baseline['key'] == key and baseline['history'] == history and all(t <= prefix.turn for _, t in history)
    assert baseline['read'] == q and observed == baseline['observed'] and target == baseline['target']
    np.testing.assert_allclose(payoff[q], baseline['values']['boolean_guarded'], atol=EPS, rtol=0.)
    peers, controls = {}, {}
    if archive is not None:
        assert [t.tolist() for t in old_tables] == archive['tables']
        np.testing.assert_allclose(original, archive['returns'], atol=EPS, rtol=0.)
        peers = {new: inputs[old] for new, old in zip(PEERS, parent.MATCHED, strict=True)}
        controls = {**baseline['comparators'], **baseline['peer_values']['boolean_guarded']}
        assert all(abs(controls[m]-payoff[i, 0]) <= EPS for m, i in peers.items())
        decoded = old_tables[q].copy()
        for i, t in baseline['edits']['boolean_guarded']:
            decoded[i] = t
        np.testing.assert_array_equal(decoded, tables[q])
    return {'key': key, 'history': history, 'incumbent': q, 'peers': peers, 'previous': controls, 'probe': probe,
            'forecast': forecast.tolist(), 'supported': [sorted(s) for s in supported], 'targets': [p[target], ordered[target]],
            'payoff': payoff.tolist(), 'tables': [t.tolist() for t in tables], 'target': int(target), 'observed': observed,
            'choices': choices, 'allowed': allowed}


def selection(row, weight):
    return policy.select(np.asarray(row['forecast']), row['incumbent'], tuple(map(set, row['supported'])), weight, MARGIN)


def learn(rows):
    return policy.fit_weight([r['key'][1] for r in rows], [r['targets'] for r in rows])


def gains(rows, names):
    result = {}
    for name in names:
        margin = np.asarray([np.asarray(r['payoff'][r['choices'][name]])-r['payoff'][r['incumbent']] for r in rows])
        result[name] = {'gain_pp': float(100*margin[:, 0].mean()), 'clean_fixes': int((margin[:, 1] > 0).sum()),
                        'clean_losses': int((margin[:, 1] < 0).sum()),
                        'switches': sum(r['choices'][name] != r['incumbent'] for r in rows)}
    return result


def training(paths, frozen, reader, calibration, reader_lock):
    source, _, manifest = AUDIT.RANK.read_split(paths.data/'train')
    assert manifest == reader_lock['datasets'][0]
    old = {tuple(r['key']): r for r in AUDIT.read(PREVIOUS/'training.json')['records']}
    rows = []
    for d, p in SCAN.shared.frame_rows(source, reader, calibration):
        rows.append(frame(d, p, frozen, None, old.pop((p.cluster, p.service, p.turn)), len(rows) < 3, None))
        if len(rows) % 1400 == 0:
            print('Training frames', len(rows), flush=True)
    assert not old and len(rows) == 5629 and sum(len(r['history']) for r in rows) == 12953
    learnt = []
    for fold in AUDIT.read(AUDIT.INPUTS['calibrated'])['folds']:
        held = set(fold['services'])
        sample = [r for r in rows if r['key'][1] in held]
        other = [r for r in rows if r['key'][1] not in held]
        assert len(sample) == fold['original_frames'] and not any(r['choices'] for r in sample)
        w = learn(other)
        for r in sample:
            r['weight'] = w
            r['choices'], r['allowed'] = selection(r, w)
        probabilities = np.asarray([r['targets'] for r in sample])
        baseline = -np.log(probabilities[:, 0]).mean()
        adjusted = -np.log(probabilities @ [1.-w, w]).mean()
        learnt.append({'held': sorted(held), 'frames': len(sample), 'weight': w,
                       'nll': [float(baseline), float(adjusted)], 'effects': gains(sample, policy.ARMS)})
    assert all(r['choices'] for r in rows)
    return {'records': rows, 'dataset': manifest, 'folds': learnt,
            'effects': gains(rows, policy.ARMS), 'all_weight': learn(rows)}


def replay(stream, frozen, baseline, original, w):
    books = [{tuple(r['key']): r for r in rows} for rows in (original, baseline)]
    result = []
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        raw, prior = (b.pop(key) for b in books)
        result.append(frame(d, p, frozen, raw, prior, len(result) < 3, w))
    assert not any(books)
    return result


def score(row, mode):
    if mode in row['previous']:
        return row['previous'][mode]
    payoff = np.asarray(row['payoff'])[:, 0]
    q = row['incumbent']
    if mode == 'all_addresses':
        return payoff.max()
    if mode == 'nominated_addresses':
        return payoff[[q, *row['peers'].values()]].max()
    if mode == 'protected_addresses':
        return payoff[row['allowed']].max()
    return payoff[q if mode == INCUMBENT else row['choices'][mode]]


def summarize(groups, inherited):
    controls = (INCUMBENT, *PEERS)
    arms = (*policy.ARMS, LOCKED, *BOUNDS)
    family = inherited+len(groups)*len(arms)*len(controls)
    result = {}
    for name, rows in groups.items():
        matrix = {m: np.asarray([score(r, m) for r in rows]) for m in (*arms, *controls)}
        pairs = [(a, m) for a in arms for m in controls]
        delta = np.column_stack([matrix[a]-matrix[m] for a, m in pairs])
        delta[np.abs(delta) < EPS] = 0.
        bounds, n = AUDIT.REPLAY.archive.intervals(rows, delta, family)
        s = {'frames': len(rows), 'dialogues': n, 'percent': {m: float(100*p.mean()) for m, p in matrix.items()},
             'paired_pp': {f'{a}/{m}': b.tolist() for (a, m), b in zip(pairs, bounds, strict=True)},
             'effects': gains(rows, (*policy.ARMS, LOCKED)),
             'positive_oracle_frames': {a: int((matrix[a]>matrix[INCUMBENT]+EPS).sum()) for a in BOUNDS}}
        result[name] = s
        print(name, s['percent'], s['effects'], flush=True)
    return family, result


def set_mode(rows, mode):
    for r in rows:
        r['choices'][LOCKED] = r['choices'][mode] if mode != INCUMBENT else r['incumbent']


def run(paths):
    paths.output.mkdir()
    baseline = PREVIOUS/'freeze.json'
    base = AUDIT.read(baseline)
    assert base['source'] == sha(parent.__file__) and base['policy'] == sha(parent.evidence.__file__)
    assert base['mode'] == 'boolean_guarded' and base['one_read'] == 1 and base['rate'] == RATE and base['margin'] == MARGIN
    assert all(base[k] == sha(PREVIOUS/f'{k}.json') for k in ('training', 'development'))
    dev, frozen, split, _, inputs, release = AUDIT.load_run(paths.data)
    assert base['inputs'] == inputs and base['release'] == release
    reader_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    calibration = AUDIT.read(AUDIT.INPUTS['calibration'])
    trained = training(paths, frozen, reader, calibration, reader_lock)
    train_path = paths.output/'training.json'
    atomic_json(train_path, trained)
    w = trained['all_weight']
    print('Training calibrated weight', w, 'folds', [f['weight'] for f in trained['folds']],
          'effects', trained['effects'], flush=True)
    old, source = (AUDIT.read(root/'development.json') for root in (PREVIOUS, SCAN.ORIGINAL))
    rows = replay(dev, frozen, old['records'], source['records'], w)
    known = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in known],
              'unseen': [r for r in rows if r['key'][1] not in known]}
    assert [len(v) for v in groups.values()] == [758, 413, 345]
    effects, unseen = gains(rows, policy.ARMS), gains(groups['unseen'], policy.ARMS)
    admitted = [m for m, g in effects.items() if trained['effects'][m]['gain_pp'] > EPS
                and g['gain_pp'] > EPS and g['clean_fixes'] >= g['clean_losses'] and unseen[m]['gain_pp'] >= -EPS]
    mode = max(admitted, key=lambda m: effects[m]['gain_pp']) if admitted else INCUMBENT
    set_mode(rows, mode)
    family, summaries = summarize(groups, old['family'])
    development = paths.output/'development.json'
    atomic_json(development, {'records': rows, 'summary': summaries, 'family': family})
    seal = paths.output/'freeze.json'
    atomic_json(seal, {'source': sha(__file__), 'policy': sha(policy.__file__), 'previous': sha(baseline),
                       'training': sha(train_path), 'development': sha(development), 'weight': w, 'mode': mode,
                       'one_read': 1, 'rate': RATE, 'margin': MARGIN, 'inputs': inputs,
                       'stage': 'development_and_previously_scored_historical'})
    print('Development lock', mode, flush=True)
    old, source = (AUDIT.read(root/'historical.json') for root in (PREVIOUS, SCAN.ORIGINAL))
    assert old['freeze'] == sha(baseline)
    audit = SCAN.count_history.historical
    roster, truth = AUDIT.read(audit.ROSTER), AUDIT.read(audit.SOURCE)
    groups = {}
    for (name, part), expected in zip(SCAN.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, manifest = AUDIT.RANK.read_split(paths.data/part, multi=True)
        assert manifest == expected
        keep = set(roster['roster'][name])
        factual = {(r['dialogue'], r['service'], r['turn']): r for r in truth['records'][name] if r['dialogue'] in keep}
        stream = AUDIT.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], factual,
                                                           reader, calibration)
        rows = replay(((d, p) for _, _, _, p, _, _, d, _ in stream), frozen,
                      old['records'][name], source['records'][name], w)
        assert not factual
        set_mode(rows, mode)
        groups[name] = rows
    family, summaries = summarize(groups, old['family'])
    atomic_json(paths.output/'historical.json', {'freeze': sha(seal), 'records': groups, 'summary': summaries, 'family': family})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args())
