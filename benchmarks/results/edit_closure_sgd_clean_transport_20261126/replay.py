"""Evaluate clean-preserving switches and closed response-table allocation."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_clean_transport as transport
from benchmarks.results.edit_closure_sgd_reachable_calibration_20261126 import replay as parent
from experiments.io import atomic_json, sha


AUDIT, SCAN, PRIOR = parent.AUDIT, parent.SCAN, parent.PRIOR
RATE, MARGIN, EPS = parent.RATE, parent.MARGIN, parent.EPS
BASE = parent.BASE
PREVIOUS = AUDIT.RESULTS/'edit_closure_sgd_reachable_calibration_20261126'/'run'
VARIANTS = {
    'fixed_public': (False, False, True),
    'fixed_persistent': (True, False, True),
    'allocated_public': (False, True, True),
    'allocated_persistent': (True, True, True),
    'allocated_clean': (True, True, False),
}
MODES = (*VARIANTS, 'locked_transport')


def forecasts(kernel, support, probability):
    """Form three joint distributions over possible reads and terminal states."""
    n = len(kernel)
    clean = np.maximum((kernel-RATE/n)/(1.-RATE), 0.)
    if support.any():
        uniform = np.broadcast_to((support/support.sum())[:, None], clean.shape)
        narrowed = (clean*support[:, None]).copy()
        sums = narrowed.sum(axis=0)
        np.divide(narrowed, sums[None, :], out=narrowed, where=sums[None, :] > 0.)
        narrowed[:, sums == 0.] = uniform[:, sums == 0.]
    else:
        narrowed = uniform = clean
    laws = ((1.-RATE)*np.stack((clean, narrowed, uniform)) + RATE/n)*probability
    return laws


def expectation(laws, table, pool):
    entries = np.searchsorted(pool, table)
    return laws[:, np.arange(len(table)), entries].sum(axis=1)


def plan(visible, prefix, fixed, beta, previous_addresses=None):
    projected, states, tables, incumbent, history, _ = parent.public(visible, prefix, fixed, previous_addresses)
    probability = parent.calibration.probabilities(projected, beta)[:-1]
    pool = projected.states
    _, scope = parent.parent.scopes(visible, prefix.turn, states)
    recap = PRIOR.confirmed.prior.recap_guard
    masks = [recap.expand_support(visible, slot, stamp, AUDIT.evidence.historical_masks(visible, slot, stamp, prefix.turn)[-1])
             for slot, stamp in history]
    menus = tuple(AUDIT.budget.decode.branches(visible, prefix, *fixed[:2]))
    laws = [forecasts((m.noisy_joint/m.prior)[:, pool], support, probability)
            for m, support in zip(menus, masks, strict=True)]
    old = tables[incumbent]
    born = np.unique(old)
    protected = born[scope[born]]
    slots = [slot for slot, _ in history]
    base_score = expectation(laws[incumbent], old, pool)
    _, reference_forecast = parent.calibration.choose(projected, np.r_[probability, 1.-probability.sum()], incumbent, MARGIN)
    np.testing.assert_allclose(base_score, reference_forecast[incumbent], rtol=0., atol=2e-12)
    decisions, trials = {}, {}
    old_hypotheses = {p: transport.support_mask(states[protected], slots[incumbent], masks[incumbent], persistent=p)
                      for p in (False, True)}
    feasible_cases = {}
    scores = [law.mean(axis=0) for law in laws]
    for name, (persistent, replan, protect_noise) in VARIANTS.items():
        left = old_hypotheses[persistent]
        chosen = incumbent, old
        highest = MARGIN
        visited = []
        for q, (candidate, right) in enumerate(zip(tables, masks, strict=True)):
            if q == incumbent:
                continue
            key = persistent, q
            if key not in feasible_cases:
                required = transport.requirements(old, left, scope, len(candidate))
                support = transport.support_mask(states[protected], slots[q], right, persistent=persistent)
                feasible_cases[key] = required, support
            required, support = feasible_cases[key]
            if replan:
                after = transport.allocate(candidate, support, required, scores[q], pool, protect_noise=protect_noise)
            else:
                after = candidate if transport.certified(candidate, support, required, protect_noise=protect_noise) else None
            if after is None:
                continue
            differences = expectation(laws[q], after, pool)-base_score
            gain = float(differences.min())
            visited.append({'address': q, 'gain': gain, 'changed_responses': int(np.count_nonzero(after != candidate))})
            if gain > highest:
                chosen, highest = (q, after), gain
        decisions[name] = chosen
        trials[name] = visited
    return states, tables, incumbent, history, scope, masks, decisions, trials


def outcomes(d, p, prepared, locked):
    states, tables, incumbent, history, scope, masks, decisions, trials = prepared
    target, observed, all_payoffs = parent.factual(d, p, states, tables)
    base = all_payoffs[incumbent].tolist()
    values, clean, noise, choices, checks, edits = {}, {}, {}, {}, {}, {}
    decisions = {**decisions, 'locked_transport': decisions[locked] if locked in decisions else (incumbent, tables[incumbent])}
    for name, (q, decoder) in decisions.items():
        variant = locked if name == 'locked_transport' else name
        persistent, _, protect_noise = VARIANTS.get(variant, (False, False, True))
        result = PRIOR.effective_score(decoder, target, observed[q])
        values[name], clean[name], noise[name] = result
        choices[name] = q
        slots = [incumbent, q]
        valid = [bool(transport.support_mask(states[[target]], history[i][0], masks[i],
                                             persistent=persistent)[observed[i], 0]) for i in slots]
        conditional = bool(scope[target] and all(valid))
        if q != incumbent and conditional:
            assert clean[name] >= base[1]
        if q != incumbent and bool(scope[target]) and protect_noise:
            assert noise[name]+EPS >= base[2]
        checks[name] = [conditional, *valid]
        if q != incumbent:
            old = tables[q]
            edits[name] = [[int(i), int(decoder[i])] for i in np.flatnonzero(decoder != old)]
    return {'key': [p.cluster, p.service, p.turn], 'history': history, 'oracle_target': int(target),
            'realized': observed, 'incumbent': incumbent, 'base': base, 'scores': values,
            'clean': clean, 'noise': noise, 'addresses': choices, 'tests': checks,
            'scoped': bool(scope[target]), 'feasible': trials, 'table_edits': edits}


def fit(paths, reader, calibration, reader_lock, fixed, beta):
    training, _, manifest = AUDIT.RANK.read_split(paths.data/'train')
    assert manifest == reader_lock['datasets'][0]
    rows = []
    for d, p in SCAN.shared.frame_rows(training, reader, calibration):
        data = plan(SCAN.shared.masked(d, p.turn), p, fixed, beta)
        rows.append(outcomes(d, p, data, BASE))
        if len(rows) % 1400 == 0:
            print('Training coverage', len(rows), flush=True)
    assert len(rows) == 5629 and sum(len(r['history']) for r in rows) == 12953
    return rows, manifest


def effects(rows, modes, locked=BASE):
    result = {}
    for m in modes:
        changes = [r for r in rows if r['addresses'][m] != r['incumbent']]
        losses = [r for r in changes if r['clean'][m] < r['base'][1]]
        source = locked if m == 'locked_transport' else m
        result[m] = {'feasible_frames': sum(bool(r['feasible'].get(source, ())) for r in rows),
                     'switches': len(changes), 'clean_fixes': sum(r['clean'][m] > r['base'][1] for r in changes),
                     'clean_losses': len(losses), 'conditional_switches': sum(r['tests'][m][0] for r in changes),
                     'clean_loss_dialogues': len({r['key'][0] for r in losses}),
                     'paired_pp': 100.*float(np.mean([r['scores'][m]-r['base'][0] for r in rows]))}
    return result


def replay(stream, old, conditioned, base, fixed, beta, mode):
    archives = [{tuple(r['key']): r for r in a} for a in (old, conditioned, base)]
    output = []
    for i, (d, p) in enumerate(stream):
        key = p.cluster, p.service, p.turn
        past, raw, prior = (receipt.pop(key) for receipt in archives)
        visible = SCAN.shared.masked(d, p.turn)
        prepared = plan(visible, p, fixed, beta, raw['addresses'])
        assert prepared[2] == past['addresses'][BASE] and prepared[3] == raw['history'] == past['history']
        assert [a.tolist() for a in prepared[1]] == raw['tables']
        if i < 3:
            blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call, 'unused'))
                                           for t in d.turns))
            check = plan(SCAN.shared.masked(blank, p.turn), p, fixed, beta, raw['addresses'])
            assert prepared[7] == check[7]
            for name, (q, arr) in prepared[6].items():
                assert q == check[6][name][0]
                np.testing.assert_array_equal(arr, check[6][name][1])
        row = outcomes(d, p, prepared, mode)
        assert row['oracle_target'] == raw['target'] and row['realized'] == raw['observed']
        np.testing.assert_allclose(row['base'], raw['returns'][row['incumbent']], atol=EPS, rtol=0.)
        assert abs(row['base'][0]-past['scores'][BASE]) < EPS
        row['scores'] = {**prior['scores'], **row['scores']}
        row['probe'] = i < 3
        output.append(row)
    assert not any(archives)
    return output


def summarize(groups, inherited, locked):
    reference = next(r[0]['scores'] for r in groups.values())
    controls = tuple(name for name in reference if name not in MODES)
    pairs = [(m, c) for m in MODES for c in controls]
    family = inherited+len(groups)*len(pairs)
    result = {}
    for name, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*MODES, *controls)}
        delta = np.column_stack([scores[m]-scores[c] for m, c in pairs])
        delta[np.abs(delta) < EPS] = 0.
        bands, size = AUDIT.REPLAY.archive.intervals(rows, delta, family)
        summary = {'frames': len(rows), 'dialogues': size, 'percent': {m: float(100.*x.mean()) for m, x in scores.items()},
                   'paired_pp': {f'{m}/{c}': b.tolist() for (m, c), b in zip(pairs, bands, strict=True)},
                   'effects': effects(rows, MODES, locked)}
        print(name, {m: summary['percent'][m] for m in MODES},
              {m: (a['switches'], a['clean_fixes'], a['clean_losses']) for m, a in summary['effects'].items()}, flush=True)
        result[name] = summary
    return family, result


def run(paths):
    previous_file = PREVIOUS/'freeze.json'
    frozen = AUDIT.read(previous_file)
    assert frozen['source'] == sha(parent.__file__) and frozen['policy'] == sha(parent.calibration.__file__)
    assert frozen['one_read'] == 1 and frozen['rate'] == RATE and frozen['margin'] == MARGIN
    stream, fixed, split, _, inputs, release = AUDIT.load_run(paths.data)
    assert inputs == frozen['inputs'] and release == frozen['development_release']
    beta = np.asarray(frozen['weights'])
    reader_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    reader_cal = AUDIT.read(AUDIT.INPUTS['calibration'])
    paths.output.mkdir()
    training, manifest = fit(paths, reader, reader_cal, reader_lock, fixed, beta)
    trained = effects(training, VARIANTS)
    trained_path = paths.output/'training.json'
    atomic_json(trained_path, {'summary': trained, 'dataset': manifest, 'records': training})
    print('Conditional checks on training', trained, flush=True)
    before, conditioned, old = (AUDIT.read(p/'development.json') for p in (parent.MODELS, SCAN.ORIGINAL, PREVIOUS))
    assert old['freeze'] == sha(previous_file)
    rows = replay(stream, before['records'], conditioned['records'], old['records'], fixed, beta, BASE)
    seen = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen],
              'unseen': [r for r in rows if r['key'][1] not in seen]}
    assert [len(v) for v in groups.values()] == [758, 413, 345]
    screen = effects(rows, VARIANTS)
    admissible = [m for m, report in screen.items() if report['paired_pp'] > EPS and not report['clean_losses']
                  and not trained[m]['clean_losses']]
    locked = max(admissible, key=lambda m: screen[m]['paired_pp']) if admissible else BASE
    for row in rows:
        if locked == BASE:
            continue
        for field in ('scores', 'clean', 'noise', 'addresses', 'tests'):
            row[field]['locked_transport'] = row[field][locked]
        if locked in row['table_edits']:
            row['table_edits']['locked_transport'] = row['table_edits'][locked]
    family, summary = summarize(groups, old['family'], locked)
    dev, seal = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(dev, {'records': rows, 'summary': summary, 'family': family})
    atomic_json(seal, {'source': sha(__file__), 'rule': sha(transport.__file__), 'previous': sha(previous_file),
                       'training': sha(trained_path), 'development': sha(dev), 'locked': locked,
                       'one_read': 1, 'rate': RATE, 'margin': MARGIN, 'variants': VARIANTS})
    print('Development lock', locked, flush=True)
    before, conditioned, old = (AUDIT.read(p/'historical.json') for p in (parent.MODELS, SCAN.ORIGINAL, PREVIOUS))
    assert old['freeze'] == sha(previous_file)
    historical = SCAN.count_history.historical
    roster, targets = AUDIT.read(historical.ROSTER), AUDIT.read(historical.SOURCE)
    groups = {}
    for (group, split_dir), expected in zip(SCAN.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, receipt = AUDIT.RANK.read_split(paths.data/split_dir, multi=True)
        assert receipt == expected
        keep = set(roster['roster'][group])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in targets['records'][group] if r['dialogue'] in keep}
        stream = AUDIT.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, reader_cal)
        groups[group] = replay(((d, p) for _, _, _, p, _, _, d, _ in stream), before['records'][group],
                               conditioned['records'][group], old['records'][group], fixed, beta, locked)
        assert not truth
    family, summary = summarize(groups, old['family'], locked)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(seal),
                                               'records': groups, 'family': family, 'summary': summary})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args())
