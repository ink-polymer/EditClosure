"""Learn a terminal-state distribution from public SGD evidence before choosing one read."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_evidence as lexical
from benchmarks import edit_closure_sgd_reachable_calibration as calibration
from benchmarks.edit_closure_sgd_compound_units import evidence as compound_evidence
from benchmarks.edit_closure_sgd_numeric_grounding import numeric_evidence
from benchmarks.results.edit_closure_sgd_interval_route_20261127 import replay as route
from experiments.io import atomic_json, sha


ORIG, AUDIT, BASE = route.ORIG, route.AUDIT, route.BASE
DESIGNS = ('raw', 'structure', 'typed')
RULES = ('mean', 'modal', 'limited_harm', 'expected_lower')
ARMS = tuple(f'{model}_{rule}' for model in DESIGNS for rule in RULES)
LOCKED = 'training_selected'
HARM_LIMIT = .05


def extra_features(d, p, states, masses, supported, claims, mapped):
    """Give the second model slot-scoped text and deterministic closure evidence."""
    panel = lexical.public_evidence(d, p.turn)
    numeric = compound_evidence(d, p.turn, numeric_evidence(d, p.turn))
    grounding = np.stack([(ordinary if count is None else count)[states[:, i]]
                          for i, (ordinary, count) in enumerate(zip(panel, numeric, strict=True))], axis=1)
    mentioned = np.column_stack((grounding.mean(axis=1), grounding.max(axis=1)))
    _, requests = AUDIT.CAL.archive.witness.terminal_bindings(d, p.turn, only_requests=True)
    aligned = np.mean([states[:, i]==v for i, v in requests.items()], axis=0) if requests else np.zeros(len(states))
    if claims:
        old = np.stack([np.isin(states[:, c.slot], c.prior) for c in claims])
        new = np.stack([states[:, c.slot]==c.value for c in claims])
        writes = np.column_stack((old.any(axis=0), new.mean(axis=0), new.all(axis=0)))
    else:
        writes = np.zeros((len(states), 3))
    pushed = np.bincount(mapped, weights=masses, minlength=len(states))
    if abs(pushed.sum()-masses.sum())>ORIG.EPS:
        raise ValueError('A public overwrite lost probability mass')
    relative = np.log(np.maximum(pushed, 1e-14))-np.log(np.maximum(masses, 1e-14))
    fits = np.column_stack((mentioned, aligned, writes, np.clip(relative, -8., 8.), (states==0).mean(axis=1)))
    outside = np.ones(len(masses), dtype=bool)
    outside[supported] = False
    weight = masses[outside]
    rest = np.average(fits[outside], weights=weight, axis=0) if weight.sum() else np.zeros(fits.shape[1])
    return np.vstack((fits[supported], rest))


def public(d, p, fixed, old, source, mode):
    # Response tables describe each hypothetical reading. No measured value is input here.
    tables = tuple(np.asarray(t) for t in old['tables'])
    supports = tuple(np.asarray(t, dtype=bool) for t in old['supports'])
    menus = tuple(AUDIT.budget.decode.branches(d, p, *fixed[:2]))
    states, prior = menus[0].states, menus[0].prior
    q = old['anchors'][BASE]
    if not len(tables)==len(menus)==len(supports):
        raise ValueError('The published response tables must cover the legal menu')
    for menu in menus:
        np.testing.assert_array_equal(menu.states, states)
        np.testing.assert_array_equal(menu.prior, prior)
    roles = np.zeros(len(states), dtype=bool)
    roles[old['role']] = True
    bindings, _ = ORIG.ALLOCATION.PRIOR.parent.scopes(d, p.turn, states)
    noisy = tuple(m.noisy_joint/m.prior for m in menus)
    core = calibration.project(tables, supports, noisy, prior, bindings, roles, .25)

    decorated, cues = route.unread.compile_tables(d, source, p.turn)
    for i, variants in decorated.items():
        if variants[mode]!=old['tables'][i]:
            raise ValueError('A public feature pass changed the locked decoder')
    rules = cues.get(mode, ())
    order = np.arange(len(states))
    preference = ORIG.previous.cue(source, 'preference')
    carrier = ORIG.previous.cue(source, 'carrier')
    rewritten = ORIG.compose.replay.policy.preference_write(order, states, preference, 'fill_blank')
    rewritten = ORIG.compose.CARRIER.policy.write_carrier(rewritten, states, carrier, 'committed_replace')
    projections = np.stack([route.unread.policy.apply(rewritten, states, slot, preference | carrier, rules)
                            for slot, _ in old['history']])
    # Only an address-invariant public overwrite enters the terminal prior features.
    mapped = np.where(np.all(projections==projections[0], axis=0), projections[0], rewritten)
    extras = extra_features(d, p, states, prior, core.states, rules, mapped)
    extended = np.column_stack((core.features, extras))
    certificate = route.policy.bounds(tables, supports, q)
    clean_risk = np.pad(certificate.clean < 0, ((0, 0), (0, 1)))
    freq = certificate.counts/certificate.sizes[:, None]
    lower = np.pad(.75*certificate.clean + .25*(freq-freq[q]), ((0, 0), (0, 1)))
    for x in (core.masses, core.features, extended, core.payoffs, lower):
        if not np.all(np.isfinite(x)):
            raise ValueError('Nonfinite public terminal features')
    return {'states': core.states.tolist(), 'masses': core.masses.tolist(), 'features': extended.tolist(),
            'structural_columns': core.features.shape[1], 'payoffs': core.payoffs.tolist(),
            'historical_risk': clean_risk.tolist(), 'lower': lower.tolist()}


def collect(stream, fixed, archive, source, mode):
    snapshots, previous = (ORIG.indexed(rows) for rows in (archive, source))
    output = []
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        old, src = snapshots.pop(key), previous.pop(key)
        expected = [[i, stamp] for i, (stamp, *_) in p.anchors]
        if old['history']!=expected or src['history']!=expected or any(t>p.turn for _, t in expected):
            raise ValueError('The public terminal model changed the available one-read menu')
        visible = ORIG.SCAN.shared.masked(d, p.turn)
        x = public(visible, p, fixed, old, src, mode)
        if len(output)<3:
            blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call)) for t in d.turns))
            repeat = public(ORIG.SCAN.shared.masked(blank, p.turn), p, fixed, old, src, mode)
            if repeat!=x:
                raise ValueError('Payoff features depended on a private terminal state or receipt')
        target, values = AUDIT.RANK.factual(d, p)
        y = int(np.ravel_multi_index(target, tuple(map(len, d.domains))))
        if y!=old['target'] or [v-2 for v in values]!=old['received']:
            raise ValueError('The same-supervision terminal truth differs from the original trace')
        label = x['states'].index(y) if y in x['states'] else len(x['states'])
        output.append({**x, 'target': label, 'key': list(key), 'anchors': old['anchors'], 'labelled_payoffs': old['payoff'],
                       'mask_probe': len(output)<3, 'paid': expected})
        if len(output)%1400==0:
            print(f'Compiled {len(output)} public terminal examples', flush=True)
    if snapshots or previous:
        raise ValueError('The official training or development prefix set changed')
    return output


def projection(row, name):
    design = np.asarray(row['features'])
    used = design[:, :row['structural_columns']] if name=='structure' else design
    return calibration.Projection(np.asarray(row['states']), np.asarray(row['masses']), used, np.asarray(row['payoffs']), ())


def learn(rows):
    return {m: calibration.fit([(r['key'][1], projection(r, m), r['target']) for r in rows]).tolist() for m in DESIGNS[1:]}


def forecast(row, fitted):
    q = row['anchors'][BASE]
    payoff = np.asarray(row['payoffs'])
    lower = np.asarray(row['lower'])
    risk = np.asarray(row['historical_risk'])
    probabilities = {'raw': np.asarray(row['masses'])}
    for name in DESIGNS[1:]:
        probabilities[name] = calibration.probabilities(projection(row, name), fitted[name])
    choices = {}
    for name, p in probabilities.items():
        np.testing.assert_allclose(p.sum(), 1., rtol=0., atol=ORIG.EPS)
        value = (payoff-payoff[q]).mean(axis=1)@p
        modal = int(p.argmax())
        ratings = {'mean': value, 'modal': np.where(lower[:, modal]>=0., value, -np.inf),
                   'limited_harm': np.where(risk@p<=HARM_LIMIT, value, -np.inf), 'expected_lower': lower@p}
        for rule, scores in ratings.items():
            candidate = int(scores.argmax())
            choices[f'{name}_{rule}'] = candidate if scores[candidate]>route.MARGIN else q
    return choices, {m: p.tolist() for m, p in probabilities.items()}


def evaluate(rows, fitted):
    output = []
    for r in rows:
        choices, probabilities = forecast(r, fitted)
        output.append({'key': r['key'], 'anchors': r['anchors'], 'target': r['target'], 'choices': choices,
                       'p': probabilities, 'payoff': r['labelled_payoffs']})
    return output


def accuracy(rows, arm, scenario):
    q = [r['anchors'].get(arm, r['choices'].get(arm)) for r in rows]
    return ORIG.expect(np.asarray([r['payoff'][idx] for r, idx in zip(rows, q, strict=True)]), scenario)


def diagnostics(rows):
    truth = np.asarray([r['target'] for r in rows])
    term = {}
    for m in DESIGNS:
        actual = np.asarray([r['p'][m][t] for r, t in zip(rows, truth, strict=True)])
        correct = np.asarray([np.argmax(r['p'][m]) for r in rows])==truth
        term[m] = {'log_loss': float(-np.log(actual).mean()), 'accuracy_pct': float(100*correct.mean())}
    base, clean = (accuracy(rows, BASE, s) for s in ('iid25', 'clean'))
    effects = {}
    for m in ARMS:
        moved = accuracy(rows, m, 'clean')-clean
        effects[m] = {'gain_pp': float(100*(accuracy(rows, m, 'iid25')-base).mean()),
                      'clean_repairs': int(np.sum(moved>0)), 'clean_losses': int(np.sum(moved<0)),
                      'switches': sum(r['choices'][m]!=r['anchors'][BASE] for r in rows)}
    return {'frames': len(rows), 'terminal': term, 'effects': effects}


def crossfit(rows, cut):
    outputs, folds = [], []
    for f in cut['folds']:
        held = set(f['services'])
        fit = [r for r in rows if r['key'][1] not in held]
        sample = [r for r in rows if r['key'][1] in held]
        if len(sample)!=f['original_frames']:
            raise ValueError('The held-service roster changed')
        weights = learn(fit)
        panel = evaluate(sample, weights)
        folds.append({'held': sorted(held), 'fitting': sorted({r['key'][1] for r in fit}), 'weights': weights,
                      **diagnostics(panel)})
        outputs.extend(panel)
        print('Training fold', sorted(held), folds[-1]['terminal'], flush=True)
    if len(ORIG.indexed(outputs))!=len(rows):
        raise ValueError('Training outputs do not cover each original frame exactly once')
    summary = diagnostics(outputs)
    approved = [m for m, g in summary['effects'].items() if g['gain_pp']>ORIG.EPS and g['clean_losses']==0
                and all(f['effects'][m]['gain_pp']>=-ORIG.EPS for f in folds)]
    selection = max(approved, key=lambda m: summary['effects'][m]['gain_pp'], default=BASE)
    return {**summary, 'approved': approved, 'selected': selection, 'folds': folds}, outputs


def summarize(rows, selected, family):
    comparisons = [(s, m, BASE) for s in route.unread.SCENARIOS for m in ARMS]
    comparisons.extend((s, LOCKED, other) for s in route.unread.SCENARIOS for other in (BASE, *ORIG.PEERS))
    delta = np.column_stack([accuracy(rows, selected if m==LOCKED else m, s)-accuracy(rows, b, s)
                             for s, m, b in comparisons])
    delta[np.abs(delta)<ORIG.EPS] = 0.
    bands, count = AUDIT.REPLAY.archive.intervals(rows, delta, family)
    return {**diagnostics(rows), 'dialogues': count, 'intervals': {'/'.join(tags): ci.tolist()
                                                                 for tags, ci in zip(comparisons, bands, strict=True)}}


def main():
    cli = ArgumentParser(description=__doc__)
    for k in ('data', 'prior', 'edits', 'interval', 'output'):
        cli.add_argument('--'+k, required=True, type=Path)
    args = cli.parse_args()
    read = AUDIT.read
    paths = {k: getattr(args, k).resolve() for k in ('prior', 'edits', 'interval')}
    start, end = paths['prior'], paths['interval']/'run'
    original, route_lock = (read(p/'freeze.json') for p in (start, end))
    archive, intervals = (read(p/'summary.json') for p in (start, end))
    edits = paths['edits']/'freeze.json'
    mode = read(edits)['mode']
    files = {stage: (start/f'{stage}.jsonl.gz', end/f'{stage}.jsonl.gz') for stage in ('training', 'development')}
    observed = tuple(sha(f) for pair in files.values() for f in pair)
    if observed!=(original['training'], route_lock['training'], archive['development'], intervals['development']) or sha(edits)!=route_lock['edits']:
        raise ValueError('The fitted terminal model must use the frozen routing and readout traces')
    parent = paths['interval']/'terminal-vote/development.json'
    prev = read(parent)
    if prev['freeze']!=sha(parent.parent/'freeze.json') or sha(end/'freeze.json')!=read(parent.parent/'freeze.json')['input']:
        raise ValueError('The archived comparison family no longer matches this routing replay')
    args.output.mkdir()
    dev, frozen, split, _, inputs, dev_release = AUDIT.load_run(args.data)
    train, _, train_release = AUDIT.RANK.read_split(args.data/'train')
    if (inputs, train_release, dev_release)!=(original['inputs'], original['dataset'], archive['dataset']):
        raise ValueError('The native releases or reader differ from the frozen inputs')
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    reader_cal = read(AUDIT.INPUTS['calibration'])
    train_rows = collect(ORIG.SCAN.shared.frame_rows(train, reader, reader_cal), frozen,
                         *(route.unread.verify.load(f) for f in files['training'][::-1]), mode)
    screen, held = crossfit(train_rows, split)
    weights = learn(train_rows)
    features = args.output/'training-features.jsonl.gz'
    oof = args.output/'training-predictions.jsonl.gz'
    ORIG.dump(features, train_rows)
    ORIG.dump(oof, held)
    seal = args.output/'freeze.json'
    atomic_json(seal, {**screen, 'source': sha(__file__), 'features': sha(features), 'training_predictions': sha(oof),
                       'interval_lock': sha(end/'freeze.json'), 'weights': weights, 'margin': route.MARGIN,
                       'harm_limit': HARM_LIMIT, 'read_budget': 1})
    print('Training-only selection', screen['selected'], screen['terminal'], screen['effects'], flush=True)
    dev_rows = collect(dev, frozen, *(route.unread.verify.load(f) for f in files['development'][::-1]), mode)
    predictions = evaluate(dev_rows, weights)
    known = set(split['seen_services'])
    groups = {'all': predictions, 'seen': [r for r in predictions if r['key'][1] in known],
               'unseen': [r for r in predictions if r['key'][1] not in known]}
    if [len(g) for g in groups.values()]!=[758, 413, 345]:
        raise ValueError('The original service views changed')
    fields, pred = (args.output/f for f in ('development-features.jsonl.gz', 'development-predictions.jsonl.gz'))
    ORIG.dump(fields, dev_rows)
    ORIG.dump(pred, predictions)
    family = prev['family']+len(groups)*len(route.unread.SCENARIOS)*(len(ARMS)+len(ORIG.PEERS)+1)
    atomic_json(args.output/'summary.json', {'scope': 'archived_development', 'freeze': sha(seal), 'features': sha(fields),
                                             'predictions': sha(pred), 'family': family,
                                             'groups': {k: summarize(v, screen['selected'], family) for k, v in groups.items()}})


if __name__=='__main__':
    main()
