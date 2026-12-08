"""Check shared public slot statements before reallocating noisy responses in SGD."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_noise_confirmation as rule
from benchmarks.results.edit_closure_sgd_noise_allocation_20261125 import replay as prior
from experiments.io import atomic_json, sha


audit, historical = prior.audit, prior.historical
MODES = ('recap_explicit', 'confirmed_same_address', 'confirmed_allocate')
CONTROLS = ('recap', 'ec2', 'independent_address', 'mi_address', 'allocated_ec2', 'allocated_independent', 'allocated_mi')
ANCHORS = {**dict.fromkeys(MODES, 'recap'), 'allocated_ec2': 'ec2',
           'allocated_independent': 'independent_address', 'allocated_mi': 'mi_address'}


def public_policy(visible, prefix, models, old):
    states, explicit, picks, supports, selection, _ = prior.prediction(visible, prefix, models, old)
    bindings = rule.confirmed_values(audit.evidence.witnesses(visible, prefix.turn))
    scope = rule.credible_states(states, explicit, bindings)
    recap = selection['recap'][0]
    arms = [('recap_explicit', recap, explicit, True), ('confirmed_same_address', recap, scope, False),
            ('confirmed_allocate', recap, scope, True), ('allocated_ec2', old['ec2'], scope, False),
            ('allocated_independent', old['independent_address'], scope, False), ('allocated_mi', old['mi_address'], scope, False)]
    actions = {m: (q, p, g, None) for m, (q, p, g) in selection.items() if m in CONTROLS}
    actions.update({m: rule.select(picks, supports, active, q, prior.RATE, prior.MARGIN, allow_switch=switch)
                    for m, q, active, switch in arms})
    return states, explicit, scope, picks, supports, actions, bindings


def frame(dialogue, prefix, old, anchor, models, probe):
    assert old['key'] == anchor['key'] == [prefix.cluster, prefix.service, prefix.turn]
    stamp = [[i, t] for i, (t, *_) in prefix.anchors]
    assert stamp == old['history'] == anchor['history'] and all(t <= prefix.turn for _, t in stamp)
    mask = audit.CAL.shared.previous.masked
    old_reads = old['addresses']
    states, explicit, scope, picks, supports, actions, bindings = public_policy(mask(dialogue, prefix.turn), prefix, models, old_reads)
    assert actions['recap'][0] == old_reads['recap']
    if probe:
        new = replace(dialogue, turns=tuple(replace(t, earlier_call=dict.fromkeys(t.earlier_call, 'masked'), reference=())
                                            for t in dialogue.turns))
        a, b, c, d, e, f, g = public_policy(mask(new, prefix.turn), prefix, models, old_reads)
        for x, y in zip((states, explicit, scope, *picks, *supports), (a, b, c, *d, *e), strict=True):
            np.testing.assert_array_equal(x, y)
        assert g == bindings
        for m, (q, p, v, s) in actions.items():
            assert (q, v, s) == (f[m][0], f[m][2], f[m][3])
            np.testing.assert_array_equal(p, f[m][1])
    reference, receipts = audit.RANK.factual(dialogue, prefix)
    truth, = np.flatnonzero(np.all(states == reference, axis=1))
    observed = [v-2 for v in receipts]
    cover = [bool(not mask.any() or mask[v]) for mask, v in zip(supports, observed, strict=True)]
    assert observed == old['observed'] and int(truth) == old['target'] and cover == old['support_realized']
    addresses, scores, clean, changes, noise, traces = {}, {}, {}, {}, {}, {}
    for m, (q, plan, gain, favored) in actions.items():
        correct = plan == truth
        addresses[m], clean[m], noise[m] = q, int(correct[observed[q]]), float(correct.mean())
        scores[m] = (1.-prior.RATE)*clean[m]+prior.RATE*noise[m]
        changes[m] = int(np.count_nonzero(picks[q] != plan))
        if m in ('recap', 'ec2', 'independent_address', 'mi_address'):
            np.testing.assert_allclose([scores[m], clean[m], noise[m]], [old[n][m] for n in ('scores', 'clean', 'noise')],
                                       rtol=0., atol=prior.EPS)
        elif changes[m] or addresses[m] != old_reads[ANCHORS[m]]:
            baseline = ANCHORS[m]
            q0, prior_decoder, _, _ = actions[baseline]
            credible = explicit if m == 'recap_explicit' else scope
            traces[m] = {'before': prior_decoder.tolist(), 'after': plan.tolist(), 'original_at_address': picks[q].tolist(),
                         'before_support': supports[q0].tolist(), 'after_support': supports[q].tolist(),
                         'credible': np.flatnonzero(credible).tolist(), 'gain': gain, 'favored': favored}
            if cover[q] and cover[q0]:
                assert clean[m] == clean[baseline]
                if credible[truth]:
                    assert scores[m]+prior.EPS >= scores[baseline]
    return {'key': old['key'], 'history': stamp, 'addresses': addresses, 'observed': observed, 'target': int(truth),
            'target_confirmed': bool(scope[truth]), 'target_explicit': bool(explicit[truth]), 'support_realized': cover,
            'num_explicit': int(explicit.sum()), 'num_confirmed': int(scope.sum()), 'binding_count': len(bindings),
            'scores': scores, 'clean': clean, 'noise': noise, 'changes': changes, 'traces': traces, 'controls': old['controls']}


def replay(stream, previous, anchor, models):
    baseline = {tuple(r['key']): r for r in previous}
    receipts = {tuple(r['key']): r for r in anchor}
    out, probes = [], 0
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        b = baseline.pop(key)
        probe = probes < 6 and b['addresses']['ec2'] != b['addresses']['recap']
        out.append(frame(dialogue, prefix, b, receipts.pop(key), models, probe))
        probes += probe
    assert not baseline and not receipts and probes == 6
    return out


def summarize(groups, history=False):
    control = (*CONTROLS, *historical.CONTROLS) if history else CONTROLS
    comparisons = [(m, c) for m in MODES for c in control]+[('confirmed_allocate', 'confirmed_same_address')]
    family = len(groups)*len(comparisons)
    summary = {}
    for tag, rows in groups.items():
        values = {m: np.asarray([r['scores'][m] for r in rows]) for m in rows[0]['scores']}
        values.update({m: np.asarray([r['controls'][m] for r in rows]) for m in control if m not in values})
        delta = np.column_stack([values[m]-values[c] for m, c in comparisons])
        delta[np.abs(delta) < prior.EPS] = 0.
        intervals, source_count = audit.REPLAY.archive.intervals(rows, delta, family)
        events = {}
        for m in MODES:
            selected = [r for r in rows if m in r['traces']]
            events[m] = {'affected': len(selected), 'change_address': sum(r['addresses'][m] != r['addresses']['recap'] for r in selected),
                         'gain': sum(r['scores'][m] > r['scores']['recap']+prior.EPS for r in selected),
                         'loss': sum(r['scores'][m] < r['scores']['recap']-prior.EPS for r in selected),
                         'clean_loss': sum(r['clean'][m] < r['clean']['recap'] for r in selected),
                         'actual_outside_scope': sum(not r['support_realized'][r['addresses'][m]] for r in selected),
                         'target_excluded': sum(not r['target_confirmed' if m != 'recap_explicit' else 'target_explicit'] for r in selected)}
        answer = {m: float(100.*x.mean()) for m, x in values.items()}
        summary[tag] = {'frames': len(rows), 'dialogues': source_count, 'percent': answer, 'events': events,
                        'credible_target': {'explicit': sum(r['target_explicit'] for r in rows),
                                            'confirmed': sum(r['target_confirmed'] for r in rows),
                                            'narrowed': sum(r['num_confirmed'] < r['num_explicit'] for r in rows)},
                        'paired_pp': {f'{m}/{c}': z.tolist() for (m, c), z in zip(comparisons, intervals, strict=True)}}
        print(tag, {m: answer[m] for m in (*MODES, *CONTROLS)}, events, summary[tag]['credible_target'], flush=True)
    return family, summary


def run(paths):
    stream, fixed, cut, anchor, model_receipts, digest = audit.load_run(paths.data)
    read = lambda p: json.loads(p.read_bytes())
    baseline = paths.previous/'freeze.json'
    config = read(baseline)
    assert config['source'] == sha(prior.__file__) and config['rule'] == sha(prior.rule.__file__)
    assert config['rate'] == .25 and config['margin'] == prior.MARGIN and config['models'] == model_receipts and config['data'] == digest
    old_dev, old_history = (paths.previous/f'{n}.json' for n in ('development', 'historical'))
    assert config['development'] == sha(old_dev) and read(old_history)['freeze'] == sha(baseline)
    dev = replay(stream, read(old_dev)['records'], anchor['records']['development'], fixed)
    seen = set(cut['seen_services'])
    panels = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    family, result = summarize(panels)
    paths.output.mkdir()
    outcome, lock = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(outcome, {'records': dev, 'summary': result, 'family': family})
    checks = result['all']
    eligible = [m for m in MODES if checks['paired_pp'][f'{m}/recap'][1] > 0. and not checks['events'][m]['clean_loss']]
    mode = max(eligible, key=lambda m: checks['percent'][m]) if eligible else 'recap'
    atomic_json(lock, {'source': sha(__file__), 'rule': sha(rule.__file__), 'previous': sha(baseline), 'mode': mode,
                       'development': sha(outcome), 'history_inputs': sha(old_history), 'stage': 'historical_diagnostic',
                       'one_read': 1, 'rate': prior.RATE, 'margin': prior.MARGIN})
    print('Frozen development choice', mode, flush=True)
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    roster, source = audit.read(historical.ROSTER), audit.read(historical.SOURCE)
    previous = read(old_history)['records']
    archived = {}
    for (group, split), digest in zip(audit.budget.previous.screen.legacy.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, receipt = audit.RANK.read_split(paths.data/split, multi=True)
        assert receipt == digest
        holdout = set(roster['roster'][group])
        raw = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in holdout}
        examples = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in holdout], raw, reader, calibration)
        archived[group] = replay(((dialogue, prefix) for _, _, _, prefix, _, _, dialogue, _ in examples), previous[group],
                                 anchor['records'][group], fixed)
        assert not raw
    family, result = summarize(archived, True)
    atomic_json(paths.output/'historical.json', {'records': archived, 'summary': result, 'family': family, 'freeze': sha(lock)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', 'previous', 'output'):
        cli.add_argument('--'+arg, type=Path, required=True)
    run(cli.parse_args())
