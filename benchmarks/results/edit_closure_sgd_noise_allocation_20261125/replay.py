"""Replay closure-preserving allocation on the original SGD development and historical cohorts."""

from argparse import ArgumentParser
from pathlib import Path
from dataclasses import replace
import json

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_noise_allocation as rule
from benchmarks.results.edit_closure_sgd_clean_agreement_20261125 import audit, historical, recap_guard
from experiments.io import atomic_json, sha


RECAP = 'edit_closure_sgd_clean_agreement_20261125/recap-guard.json'
RATE, MARGIN, EPS = .25, audit.forecast.MARGIN, audit.EPS
PRIMARY = ('same_address', 'allocated')
MATCHED = ('recap', 'ec2', 'independent_address', 'mi_address', 'same_address_independent', 'same_address_mi')


def prediction(visible, prefix, fixed, old):
    base = old['ec2']
    states, credible, picks, supports, _, eligible, constants, changes = audit.public_decisions(visible, prefix, fixed, base)
    supports = [recap_guard.expand_support(visible, slot, stamp, mask)
                for (slot, (stamp, *_)), mask in zip(prefix.anchors, supports, strict=True)]
    active = constants[base]
    recap = base
    if active is not None and rule.common_clean_state(picks[base], supports[base]) == active:
        accepted = [q for q in eligible if rule.common_clean_state(picks[q], supports[q]) == active]
        best = max(accepted, key=lambda q: (changes[q, active], q == base, -q))
        if changes[best, active] > MARGIN:
            recap = best
    addresses = {'recap': recap, 'ec2': base, **{k: old[k] for k in ('independent_address', 'mi_address')}}
    selection = {m: (q, picks[q], 0.) for m, q in addresses.items()}
    opportunities = {}
    for m, anchor, new_address in (('same_address', base, False), ('allocated', base, True),
                                   ('same_address_independent', old['independent_address'], False),
                                   ('same_address_mi', old['mi_address'], False)):
        selected, options = rule.select(picks, supports, credible, anchor, RATE, MARGIN,
                                        addresses=None if new_address else (anchor,))
        selection[m], opportunities[m] = selected, options
    return states, credible, picks, supports, selection, opportunities


def frame(dialogue, prefix, sealed, anchor, fixed, probe=False):
    key = prefix.cluster, prefix.service, prefix.turn
    history = [[slot, stamp] for slot, (stamp, *_) in prefix.anchors]
    assert list(key) == sealed['key'] == anchor['key'] and history == sealed['history'] == anchor['history']
    assert anchor['current'] == sealed['addresses']['ec2'] and all(t <= prefix.turn for _, t in history)
    mask = audit.CAL.shared.previous.masked
    visible = mask(dialogue, prefix.turn)
    states, credible, picks, supports, selections, options = prediction(visible, prefix, fixed, sealed['addresses'])
    assert selections['recap'][0] == sealed['addresses']['clean_agreement']
    if probe:
        altered = replace(dialogue, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call, 'masked'))
                                                for t in dialogue.turns))
        a, c, p, s, decisions, ways = prediction(mask(altered, prefix.turn), prefix, fixed, sealed['addresses'])
        assert ways == options
        for left, right in zip((states, credible, *picks, *supports), (a, c, *p, *s), strict=True):
            np.testing.assert_array_equal(left, right)
        for m, (q, plan, gain) in selections.items():
            assert decisions[m][0] == q and decisions[m][2] == gain
            np.testing.assert_array_equal(decisions[m][1], plan)
    reason, observed = audit.RANK.factual(dialogue, prefix)
    actual = [v-2 for v in observed]
    target, = np.flatnonzero(np.all(states == reason, axis=1))
    for q, picks_here in enumerate(picks):
        entry = anchor['evidence'][q]
        assert actual[q] == entry[0]
        np.testing.assert_array_equal(picks_here == target, np.array(entry[1], dtype=bool))
    selected, score, clean, corrupt, gain, changed, traces = {}, {}, {}, {}, {}, {}, {}
    cover = [bool(not s.any() or s[y]) for s, y in zip(supports, actual, strict=True)]
    for name, (q, plan, estimate) in selections.items():
        hit = plan == target
        selected[name], clean[name], corrupt[name] = q, int(hit[actual[q]]), float(hit.mean())
        score[name] = (1.-RATE)*clean[name]+RATE*corrupt[name]
        gain[name] = estimate
        changed[name] = int(np.count_nonzero(plan != picks[q]))
        if changed[name]:
            traces[name] = {'plan': plan.tolist(), 'old': picks[q].tolist(), 'scope': supports[q].tolist()}
    for name in ('recap', 'ec2', 'independent_address', 'mi_address'):
        k = 'clean_agreement' if name == 'recap' else name
        np.testing.assert_allclose((score[name], clean[name], corrupt[name]), [sealed[s][k] for s in ('scores', 'clean', 'noise')],
                                   rtol=0., atol=EPS)
    for m, b in (('same_address', 'ec2'), ('allocated', 'ec2'), ('same_address_independent', 'independent_address'),
                 ('same_address_mi', 'mi_address')):
        if cover[selected[m]] and cover[selected[b]]:
            assert clean[m] == clean[b]
            if credible[target]:
                assert score[m]+EPS >= score[b]
    return {'key': sealed['key'], 'history': history, 'addresses': selected, 'observed': actual, 'target': int(target),
            'scores': score, 'clean': clean, 'noise': corrupt, 'estimated_shared_gain': gain, 'changed_noise_responses': changed,
            'public_credible_states': np.flatnonzero(credible).tolist(), 'eligible': options, 'support_realized': cover,
            'traces': traces, 'controls': sealed.get('controls', {})}


def replay(stream, prior, anchor, fixed):
    older = {tuple(row['key']): row for row in prior}
    truth = {tuple(row['key']): row for row in anchor}
    rows, probes = [], 0
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        seen = older.pop(key)
        probe = probes < 6 and seen['addresses']['ec2'] != seen['addresses']['clean_agreement']
        rows.append(frame(dialogue, prefix, seen, truth.pop(key), fixed, probe))
        probes += probe
    assert not older and not truth and probes == 6
    return rows


def summarize(groups, *, history):
    controls = (*MATCHED, *historical.CONTROLS) if history else MATCHED
    pairs = [(m, c) for m in PRIMARY for c in controls]+[('allocated', 'same_address')]
    family = len(groups)*len(pairs)
    summary = {}
    for group, rows in groups.items():
        values = {m: np.asarray([r['scores'][m] for r in rows]) for m in rows[0]['scores']}
        values.update({m: np.asarray([r['controls'][m] for r in rows]) for m in controls if m not in values})
        # The joint-vs-fixed comparison isolates the effect of the address choice.
        diffs = np.column_stack([values[m]-values[c] for m, c in pairs])
        diffs[np.abs(diffs) < EPS] = 0.
        bounds, size = audit.REPLAY.archive.intervals(rows, diffs, family)
        events = {}
        for m in PRIMARY:
            altered = [r for r in rows if r['changed_noise_responses'][m] or r['addresses'][m] != r['addresses']['ec2']]
            events[m] = {'active': len(altered), 'changed_address': sum(r['addresses'][m] != r['addresses']['ec2'] for r in altered),
                         'gains': sum(r['scores'][m] > r['scores']['ec2']+EPS for r in altered),
                         'losses': sum(r['scores'][m] < r['scores']['ec2']-EPS for r in altered),
                         'new_clean_errors': sum(r['clean'][m] < r['clean']['ec2'] for r in altered),
                         'support_violations': sum(any(not r['support_realized'][r['addresses'][q]] for q in ('ec2', m)) for r in altered),
                         'target_outside_credible': sum(r['target'] not in r['public_credible_states'] for r in altered)}
        summary[group] = {'frames': len(rows), 'dialogues': size, 'percent': {m: float(100*a.mean()) for m, a in values.items()},
                          'paired_pp': {f'{m}/{c}': b.tolist() for (m, c), b in zip(pairs, bounds, strict=True)}, 'events': events}
        print(group, {m: summary[group]['percent'][m] for m in (*PRIMARY, *MATCHED)}, events, flush=True)
    return family, summary


def run(paths):
    stream, fixed, cut, anchor, inputs, digest = audit.load_run(paths.data)
    recap = audit.read(RECAP)
    assert recap['policy'] == sha(recap_guard.__file__) and recap['private_input_probes'] == 18
    assert recap['historical_reference'] == sha(audit.RESULTS/'edit_closure_sgd_clean_agreement_20261125/history/historical.json')
    dev = replay(stream, recap['development_records'], anchor['records']['development'], fixed)
    seen = set(cut['seen_services'])
    panel = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    family, report = summarize(panel, history=False)
    paths.output.mkdir()
    dev_path, freeze = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(dev_path, {'records': dev, 'summary': report, 'ci_family': family})
    locked = 'allocated' if report['all']['paired_pp']['allocated/recap'][1] > 0. and not report['all']['events']['allocated']['new_clean_errors'] else 'recap'
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(rule.__file__), 'recap': sha(audit.RESULTS/RECAP),
                         'data': digest, 'models': inputs, 'development': sha(dev_path), 'mode': locked,
                         'rate': RATE, 'margin': MARGIN, 'one_read': 1, 'stage': 'previously_scored_historical_diagnostic'})
    print('Frozen development choice', locked, flush=True)
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    roster = audit.read(historical.ROSTER)
    source = audit.read(historical.SOURCE)
    history = {}
    for (group, split), release in zip(audit.budget.previous.screen.legacy.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, receipt = audit.RANK.read_split(paths.data/split, multi=True)
        assert receipt == release
        keep = set(roster['roster'][group])
        raw = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in keep}
        frames = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], raw, reader, calibration)
        samples = ((dialogue, prefix) for _, _, _, prefix, _, _, dialogue, _ in frames)
        history[group] = replay(samples, recap['historical_records'][group], anchor['records'][group], fixed)
        assert not raw
    family, report = summarize(history, history=True)
    atomic_json(paths.output/'historical.json', {'records': history, 'summary': report, 'ci_family': family, 'freeze': sha(freeze)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', 'output'):
        cli.add_argument('--'+arg, type=Path, required=True)
    run(cli.parse_args())
