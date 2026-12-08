"""Limit price masking to numeric evidence and keep venue grounding orthogonal."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import re

import joblib
import numpy as np

from benchmarks.results.edit_closure_sgd_context_scope_20261125 import replay as trial
from experiments.io import atomic_json, sha


audit, rule, scan = trial.audit, trial.rule, trial.scan
MODES = ('role_scoped', 'role_scoped_veto')
PRICE_STATEMENT = re.compile(r'^(?:the\s+)?(?:(?:tickets?|room|fare)\s+)?(?:prices?|costs?|fees?)\s+(?:is|are|will be|would be)\b', re.I)


def numeric_system(text):
    clauses = (c.strip() for c in rule.CLAUSE.findall(text))
    return ' '.join(c for c in clauses if not rule.PRICE_QUERY.search(c) and
                    (not PRICE_STATEMENT.search(c) or rule.TRANSACTION.search(c)))


def scopes(visible, turn, states):
    grounded = rule.project(visible, price=False, venue=True)
    narrow = {i for i, u in enumerate(scan.count.rule.units(visible)) if u}
    if not narrow:
        return rule.scopes(grounded, turn, states, audit.evidence.witnesses)
    numeric = replace(grounded, turns=tuple(replace(t, user=rule.mask_price(t.user, system=False), system=numeric_system(t.system))
                                            for t in grounded.turns))
    direct, _ = rule.terminal_bindings(numeric, turn, only_requests=True)
    explicit = rule.scoped(states, np.ones(len(states), dtype=bool), direct)
    categorical = rule.confirmed_values(audit.evidence.witnesses(grounded, turn))
    quantities = rule.confirmed_values(audit.evidence.witnesses(numeric, turn))
    merged = {k: v for k, v in categorical.items() if k not in narrow} | {k: v for k, v in quantities.items() if k in narrow}
    original = rule.credible_states(states, explicit, merged)
    terminal, _ = rule.trace(numeric, turn)
    return original, rule.scoped(states, original, terminal[1])


def compare(d, p, a, b, fixed):
    visible = scan.shared.masked(d, p.turn)
    states, _, supports, tables, _, _, _ = scan.prior.decisions(visible, p, fixed, a['addresses'])
    old, revised = scopes(visible, p.turn, states)
    base = a['addresses'][trial.BASE]
    prior = b['addresses'][trial.LITERAL]
    menus = tuple(audit.budget.decode.branches(visible, p, *fixed[:2]))
    joint = menus[0].prior
    independent = audit.CAL.energy.independent(joint, states, tuple(map(len, visible.domains)))
    channels = [(m.noisy_joint/m.prior, joint, independent) for m in menus]
    q, guard, gains = rule.selection(states, revised, tables, supports, channels, base, trial.MARGIN, trial.RATE)
    yield_choices = (q, prior if guard[prior] else q)
    assert [v.tolist() for v in tables] == a['tables']
    gold, receipts = audit.RANK.factual(d, p)
    pos, = np.flatnonzero((states == gold).all(axis=1))
    assert pos == a['target'] and [v-2 for v in receipts] == a['observed']
    measures = [scan.prior.effective_score(t, pos, v-2) for t, v in zip(tables, receipts, strict=True)]
    np.testing.assert_allclose(measures, a['returns'], atol=trial.EPS, rtol=0.)
    scores, clean, noise, addresses = (b[k].copy() for k in ('scores', 'clean', 'noise', 'addresses'))
    for name, index in zip(MODES, yield_choices, strict=True):
        addresses[name] = index
        scores[name], clean[name], noise[name] = measures[index]
    return {'key': a['key'], 'history': a['history'], 'scores': scores, 'clean': clean, 'noise': noise, 'addresses': addresses,
            'cover': [bool(old[pos]), bool(revised[pos])], 'guard': guard, 'gain': gains.tolist()}


def replay(stream, a, b, fixed):
    books = [{tuple(r['key']): r for r in src} for src in (a, b)]
    result = []
    for d, p in stream:
        key = (p.cluster, p.service, p.turn)
        first, second = (book.pop(key) for book in books)
        assert first['history'] == second['history'] == [[i, t] for i, (t, *_) in p.anchors]
        result.append(compare(d, p, first, second, fixed))
    assert not any(books)
    return result


def summarize(groups, family, controls):
    comparisons = [(m, b) for m in MODES for b in controls]
    family += len(comparisons)*len(groups)
    output = {}
    for group, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*MODES, *controls)}
        delta = np.column_stack([scores[m]-scores[c] for m, c in comparisons])
        delta[np.abs(delta) < trial.EPS] = 0.
        interval, n = audit.REPLAY.archive.intervals(rows, delta, family)
        result = {'frames': len(rows), 'dialogues': n, 'outside': [sum(not r['cover'][i] for r in rows) for i in range(2)],
                  'percent': {m: float(100*v.mean()) for m, v in scores.items()},
                  'paired_pp': {f'{m}/{c}': rng.tolist() for (m, c), rng in zip(comparisons, interval, strict=True)}}
        result['effects'] = {m: {'clean_repairs': sum(r['clean'][m] > r['clean'][trial.BASE] for r in rows),
                                'clean_losses': sum(r['clean'][m] < r['clean'][trial.BASE] for r in rows),
                                'switches': sum(r['addresses'][m] != r['addresses'][trial.BASE] for r in rows)} for m in MODES}
        output[group] = result
        print(group, {m: result['percent'][m] for m in (*MODES, trial.LITERAL)}, result['effects'], flush=True)
    return family, output


def run(paths):
    broad = paths.previous.resolve()
    lock = audit.read(broad/'freeze.json')
    assert lock['source'] == sha(trial.__file__) and lock['rule'] == sha(rule.__file__)
    assert lock['development'] == sha(broad/'development.json') and lock['training'] == sha(broad/'training-audit.json')
    assert (lock['one_read'], lock['rate'], lock['margin']) == (1, trial.RATE, trial.MARGIN)
    paths.output.mkdir()
    stream, fixed, split, _, inputs, release = audit.load_run(paths.data)
    assert inputs == lock['inputs'] and release == lock['release']
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    training, _, digest = audit.RANK.read_split(paths.data/'train')
    assert digest == reader_lock['datasets'][0]
    old = audit.read(broad/'training-audit.json')
    observed = []
    for (d, p), row in zip(scan.shared.frame_rows(training, reader, calibration), old['records'], strict=True):
        visible = scan.shared.masked(d, p.turn)
        assert [p.cluster, p.service, p.turn] == row['key']
        states, _, _, _ = audit.CAL.energy.public(visible, p, fixed[0])
        old_scope, revised = scopes(visible, p.turn, states)
        idx, = np.flatnonzero((states == d.turns[p.turn].reference).all(axis=1))
        observed.append({'key': row['key'], 'before': row['cover'][0], 'after': [bool(old_scope[idx]), bool(revised[idx])]})
    training_path = paths.output/'training.json'
    atomic_json(training_path, {'records': observed, 'previous': sha(broad/'training-audit.json')})
    print('Role-scoped training truth outside', [sum(not r['after'][i] for r in observed) for i in range(2)], flush=True)
    source_paths = (scan.ORIGINAL/'development.json', broad/'development.json')
    original, baseline = map(audit.read, source_paths)
    development = replay(stream, original['records'], baseline['records'], fixed)
    seen = set(split['seen_services'])
    groups = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
              'unseen': [r for r in development if r['key'][1] not in seen]}
    controls = (*trial.DEV_CONTROLS, *rule.MODES)
    family, stats = summarize(groups, baseline['family'], controls)
    dev, seal = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(dev, {'records': development, 'family': family, 'summary': stats})
    primary = stats['all']
    admissible = [m for m in MODES if not any(r['clean'][m] < r['clean'][trial.LITERAL] for r in development) and
                  primary['percent'][m] >= primary['percent'][trial.LITERAL] and
                  all(primary['paired_pp'][f'{m}/{c}'][1] > 0. for c in (trial.BASE, *scan.prior.BASELINES))]
    selected = max(admissible, key=lambda m: primary['percent'][m]) if admissible else lock['mode']
    atomic_json(seal, {'source': sha(__file__), 'broad': sha(broad/'freeze.json'), 'training': sha(training_path),
                       'development': sha(dev), 'parent_development': [sha(p) for p in source_paths], 'mode': selected,
                       'one_read': 1, 'rate': trial.RATE, 'margin': trial.MARGIN, 'stage': 'development_only'})
    print('Role-scoped lock from development', selected, flush=True)
    historical_paths = (scan.ORIGINAL/'historical.json', broad/'historical.json')
    older, history = map(audit.read, historical_paths)
    assert history['freeze'] == sha(broad/'freeze.json')
    sources = scan.count_history.historical
    roster, target = audit.read(sources.ROSTER), audit.read(sources.SOURCE)
    out = {}
    for (g, part), expected in zip(scan.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, receipt = audit.RANK.read_split(paths.data/part, multi=True)
        assert expected == receipt
        keep = set(roster['roster'][g])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in target['records'][g] if r['dialogue'] in keep}
        frames = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, calibration)
        out[g] = replay(((d, p) for _, _, _, p, _, _, d, _ in frames), older['records'][g], history['records'][g], fixed)
        assert not truth
    family, stats = summarize(out, history['family'], (*trial.HISTORY_CONTROLS, *rule.MODES))
    atomic_json(paths.output/'historical.json', {'records': out, 'family': family, 'summary': stats, 'freeze': sha(seal),
                                               'parents': [sha(p) for p in historical_paths], 'stage': 'historical_diagnostic'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for argument in ('data', 'previous', 'output'):
        cli.add_argument('--'+argument, required=True, type=Path)
    run(cli.parse_args())
