"""Recompile each legal SGD read with the frozen composed decoder, then test acquisition."""

from argparse import ArgumentParser
from dataclasses import replace
from gzip import GzipFile
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_sgd_noise as noise
from benchmarks import edit_closure_sgd_boolean_acquisition as selector
from benchmarks.edit_closure_sgd_conditioned_selection import supported_states
from benchmarks.results.edit_closure_sgd_composition_noise_20261127 import replay as previous
from experiments.io import atomic_binary, atomic_json, sha


AUDIT, SCAN, ALLOCATION, compose = previous.AUDIT, previous.SCAN, previous.ALLOCATION, previous.compose
BASE, PEERS = previous.BASE, previous.PEERS
MARGIN, EPS = ALLOCATION.MARGIN, ALLOCATION.EPS
ALLOCATED = compose.CARRIER.parent.ROOT
OLD_NOISE = Path(previous.__file__).parent/'run'
SCORES = ('clean', 'uniform', 'shift')
LOCKED = 'training_selected'
ORACLES = ('all_addresses', 'no_clean_loss')
CONTROLS = (BASE, *PEERS)


def allocate(table, states, pool, scope, slot, support, laws):
    """Extend the archived visible_protect_all allocation to a legal address."""
    required, fixed = ALLOCATION.policy.protection(states, table, slot, support, scope,
                                                   persistent=False, all_clean=True)
    objective = laws*scope[pool]
    edited = ALLOCATION.policy.optimize(table, required, fixed, objective.mean(axis=0), pool)
    rows = np.arange(len(table))
    gain = (objective[:, rows, np.searchsorted(pool, edited)]
            - objective[:, rows, np.searchsorted(pool, table)]).sum(axis=1)
    return edited if gain.min() > MARGIN else table


def public(visible, prefix, frozen, archived):
    _, states, old, incumbent, history, _ = ALLOCATION.PRIOR.public(visible, prefix, frozen, archived)
    _, scope = ALLOCATION.PRIOR.parent.scopes(visible, prefix.turn, states)
    claims = ALLOCATION.prior.parent.evidence.trace(visible, prefix.turn)
    boolean = selector.edit_map(states, scope, claims, prefix.turn)
    tables = [boolean[t] for t in old]
    pool = np.unique(np.concatenate(tables))
    carrier = compose.CARRIER.policy.carrier_evidence(visible, prefix.turn)['committed_replace']
    preference = compose.replay.policy.preference_edits(visible, prefix.turn)['fill_blank']
    mapping = compose.replay.policy.preference_write(np.arange(len(states)), states, preference, 'fill_blank')
    mapping = compose.CARRIER.policy.write_carrier(mapping, states, carrier, 'committed_replace')
    revised = np.zeros_like(scope)
    revised[mapping[scope]] = True

    menus = tuple(AUDIT.budget.decode.branches(visible, prefix, *frozen[:2]))
    prior = menus[0].prior
    recap = ALLOCATION.PRIOR.PRIOR.confirmed.prior.recap_guard
    original, composed, forecast, supported = [], [], [], []
    for menu, table, (slot, stamp) in zip(menus, tables, history, strict=True):
        np.testing.assert_array_equal(menu.states, states)
        np.testing.assert_array_equal(menu.prior, prior)
        support = recap.expand_support(visible, slot, stamp, AUDIT.evidence.historical_masks(visible, slot, stamp, prefix.turn)[-1])
        laws = ALLOCATION.prior.TRANSPORT.forecasts(menu.noisy_joint/menu.prior, support, prior)
        response = allocate(table, states, pool, scope, slot, support, laws[:, :, pool])
        final = mapping[response]
        if len(final) != len(visible.domains[slot])-2 or len(final) != len(support):
            raise ValueError('A candidate did not preserve the historical response alphabet')
        original.append(response.tolist())
        composed.append(final.tolist())
        forecast.append(selector.expectation(laws, final, mapping).tolist())
        supported.append(sorted(supported_states(final, support, revised)))
    pushed = np.bincount(mapping, weights=prior, minlength=len(states))
    np.testing.assert_allclose(pushed.sum(), prior.sum(), rtol=0., atol=EPS)
    plan = {'history': history, 'incumbent': incumbent, 'original': original, 'composed': composed,
            'forecast': forecast, 'supported': supported, 'state_count': len(states),
            'carrier': carrier, 'preference': preference}
    return plan, states, prior, pushed, tables


def score(table, target, y):
    hit = np.asarray(table) == target
    return [int(hit[y]), float(hit.mean()), int(hit[(y+1) % len(hit)])]


def expect(payoffs, scenario):
    rate, kind = noise.SCENARIOS[scenario]
    return (1-rate)*payoffs[..., 0]+rate*payoffs[..., 2 if kind == 'shift' else 1]


def choices(row, weight):
    chosen, allowed = selector.select(np.asarray(row['forecast']), row['incumbent'],
                                      tuple(map(frozenset, row['supported'])), weight, MARGIN)
    return chosen, allowed


def frame(dialogue, prefix, frozen, readings, before, components, previous_dev, archived, probe, weight, mode):
    key = [prefix.cluster, prefix.service, prefix.turn]
    visible = SCAN.shared.masked(dialogue, prefix.turn)
    plan, states, prior, pushed, boolean = public(visible, prefix, frozen, archived)
    if probe:
        blank = replace(dialogue, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                             for t in dialogue.turns))
        other = public(SCAN.shared.masked(blank, prefix.turn), prefix, frozen, archived)
        if plan != other[0]:
            raise ValueError('A public plan changed when hidden values and references were blanked')
        for first, second in zip((states, prior, pushed, *boolean), (*other[1:4], *other[4]), strict=True):
            np.testing.assert_array_equal(first, second)
    if weight is not None:
        plan['choices'], plan['allowed'] = choices(plan, weight)
        plan['choices'][LOCKED] = plan['incumbent'] if mode == BASE else plan['choices'][mode]

    # Recover the reference and factual receipts only after constructing all public decisions.
    label, actual = AUDIT.RANK.factual(dialogue, prefix)
    target, = np.flatnonzero(np.all(states == label, axis=1))
    observed = [v-2 for v in actual]
    if (before['key'] != key or before['history'] != plan['history'] or before['target'] != target
            or before['received'] != observed or before['addresses'][BASE] != plan['incumbent']
            or any(stamp > prefix.turn for _, stamp in plan['history'])
            or len(set(map(tuple, plan['history']))) != len(observed)):
        raise ValueError('The legal address menu or raw factual trace differs from the archive')
    if readings['tables'] != [t.tolist() for t in boolean]:
        raise ValueError('The pre-allocation Boolean tables changed')
    payoff = np.asarray([score(t, target, v) for t, v in zip(plan['composed'], observed, strict=True)])
    original = np.asarray([score(t, target, v) for t, v in zip(plan['original'], observed, strict=True)])
    for arm, q in before['addresses'].items():
        ref = before['new'][arm]['visible_protect_all']
        np.testing.assert_allclose([expect(original[q], 'iid25'), *original[q, :2]], ref, rtol=0., atol=EPS)
    q = plan['incumbent']
    a, b = components
    if (a['candidate_table'] != plan['original'][q] or b['candidate_table'] != plan['original'][q]
            or compose.patches(a, 'committed_replace') != plan['carrier']
            or compose.patches(b, 'fill_blank') != plan['preference']):
        raise ValueError('The component replay changed an archived table or public cue')
    carrier_then_preference = compose.replay.policy.preference_write(
        np.asarray(a['edited_tables']['committed_replace']), states, plan['preference'], 'fill_blank')
    np.testing.assert_array_equal(carrier_then_preference, plan['composed'][q])
    if previous_dev is not None:
        for name, index in before['addresses'].items():
            if name in previous_dev['combined_tables']:
                np.testing.assert_array_equal(plan['composed'][index], previous_dev['combined_tables'][name])
            if abs(expect(payoff[index], 'iid25')-previous_dev['scores']['combined'][name]) > EPS:
                raise ValueError('A composed matched control changed on replay')
    return {**plan, 'key': key, 'target': int(target), 'observed': observed, 'anchors': before['addresses'],
            'payoff': payoff.tolist(), 'prior_payoff': original.tolist(),
            'target_probability': [float(prior[target]), float(pushed[target])], 'mask_probe': probe}


def fit_weight(rows):
    return selector.fit_weight([r['key'][1] for r in rows], [r['target_probability'] for r in rows])


def switch_effects(rows):
    result = {}
    for arm in selector.ARMS:
        old, new = (np.asarray([r['payoff'][q(r)] for r in rows]) for q in
                    (lambda r: r['incumbent'], lambda r: r['choices'][arm]))
        delta = expect(new, 'iid25')-expect(old, 'iid25')
        result[arm] = {'iid25_gain_pp': float(100*delta.mean()), 'clean_fixes': int(np.sum(new[:, 0]>old[:, 0])),
                       'clean_losses': int(np.sum(new[:, 0]<old[:, 0])),
                       'switches': sum(r['incumbent'] != r['choices'][arm] for r in rows)}
    return result


def fit(rows, split):
    folds = []
    for fold in split['folds']:
        held = set(fold['services'])
        sample = [r for r in rows if r['key'][1] in held]
        other = [r for r in rows if r['key'][1] not in held]
        if len(sample) != fold['original_frames'] or any('choices' in r for r in sample):
            raise ValueError('The original held-service training partition changed')
        weight = fit_weight(other)
        for r in sample:
            r['choices'], r['allowed'] = choices(r, weight)
        folds.append({'held_services': sorted(held), 'frames': len(sample), 'weight': weight, 'effects': switch_effects(sample)})
    overall = switch_effects(rows)
    admitted = [a for a, effects in overall.items() if effects['iid25_gain_pp'] > EPS and effects['clean_losses'] == 0
                and all(f['effects'][a]['iid25_gain_pp'] >= -EPS for f in folds)]
    mode = max(admitted, key=lambda a: overall[a]['iid25_gain_pp'], default=BASE)
    return {'mode': mode, 'weight': fit_weight(rows), 'folds': folds, 'effects': overall, 'admitted': admitted,
            'criterion': 'positive pooled IID25, no clean losses, no negative held-service fold'}


def ceiling(r, scenario):
    factual = np.asarray(r['payoff'])
    values = expect(factual, scenario)
    clean = factual[:, 0]
    return [float(values.max()), float(values[clean >= clean[r['incumbent']]].max())]


def summarize(rows, family, old_noise):
    methods = (*CONTROLS, *selector.ARMS, LOCKED, *ORACLES)
    comparisons = [(s, a, b) for s in noise.SCENARIOS for a in (*selector.ARMS, LOCKED) for b in CONTROLS]
    values, summary = {}, {}
    for s in noise.SCENARIOS:
        panel = []
        for r in rows:
            row = expect(np.asarray(r['payoff']), s)
            scores = {m: float(row[q]) for m, q in {**r['anchors'], **r['choices']}.items()}
            scores.update(zip(ORACLES, ceiling(r, s), strict=True))
            control = {'combined': scores[BASE], **{m: scores[m] for m in PEERS}}
            archived = old_noise[tuple(r['key'])]['scenarios'][s]
            if any(abs(archived[m]['expected']-v)>EPS for m, v in control.items()):
                raise ValueError('A fixed-address result disagrees with the original noise replay')
            if any(scores[m] > scores[ORACLES[0]]+EPS for m in (*CONTROLS, *selector.ARMS, LOCKED)):
                raise ValueError('The all-address ceiling is below a selectable address')
            panel.append([scores[m] for m in methods])
        values[s] = dict(zip(methods, np.asarray(panel).T, strict=True))
        base = values[s][BASE]
        summary[s] = {'accuracy_pct': {m: float(100*v.mean()) for m, v in values[s].items()},
                      'headroom': {m: {'gain_pp': float(100*(values[s][m]-base).mean()),
                                       'frames': int(np.count_nonzero(values[s][m]-base > EPS)),
                                       'dialogues': len({r['key'][0] for r, delta in zip(rows, values[s][m]-base, strict=True)
                                                         if delta > EPS})} for m in ORACLES}, 'paired_pp': {}}
    contrasts = np.column_stack([values[s][a]-values[s][b] for s, a, b in comparisons])
    contrasts[np.abs(contrasts)<EPS] = 0.
    intervals, dialogues = AUDIT.REPLAY.archive.intervals(rows, contrasts, family)
    for (s, a, b), (mid, low, high) in zip(comparisons, intervals, strict=True):
        verdict = 'win' if low > 0 else 'loss' if high < 0 else 'tie' if low == mid == high == 0 else 'inconclusive'
        summary[s]['paired_pp'][f'{a}/{b}'] = {'interval': [mid, low, high], 'verdict': verdict}
    clean = [r for r in rows if r['payoff'][r['incumbent']][0] == 0]
    failure = {'incumbent_errors': len(clean),
               'recoverable_by_address': sum(any(p[0] for p in r['payoff']) for r in clean),
               'emits_target_only_off_clean': sum(not any(p[0] for p in r['payoff']) and any(p[1] for p in r['payoff']) for r in clean),
               'target_missing_from_all_tables': sum(not any(p[1] for p in r['payoff']) for r in clean)}
    if len(clean) != sum(v for k, v in failure.items() if k != 'incumbent_errors'):
        raise ValueError('The clean error buckets do not partition the errors')
    return {'frames': len(rows), 'dialogues': dialogues, 'legal_addresses': sum(len(r['history']) for r in rows),
            'clean_errors': failure, 'selector_effects': switch_effects(rows), 'scenarios': summary}


def indexed(rows):
    book = {tuple(r['key']): r for r in rows}
    if len(book) != len(rows):
        raise ValueError('A replay contains duplicate frame identifiers')
    return book


def run(stream, frozen, part, dev, weight=None, mode=None):
    components = (compose.replay.PRIOR, previous.CAMPAIGN/'run')
    inputs = [indexed(AUDIT.read(path/f'{part}.json')['records'])
              for path in (ALLOCATION.PREVIOUS, ALLOCATED, *components)]
    old = indexed(dev['records']) if dev is not None else None
    archive = indexed(AUDIT.read(SCAN.ORIGINAL/'development.json')['records']) if old is not None else None
    rows = []
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        readings, before, carrier, preference = (b.pop(key) for b in inputs)
        rows.append(frame(dialogue, prefix, frozen, readings, before, (carrier, preference),
                          None if old is None else old.pop(key), None if archive is None else archive.pop(key)['addresses'],
                          len(rows)<3, weight, mode))
        if len(rows)%500 == 0:
            print(f'Recompiled {len(rows)} {part} frames', flush=True)
    if any(inputs) or old or archive:
        raise ValueError('The native replay missed original frames')
    return rows


def dump(path, rows):
    with atomic_binary(path, replace=False) as file:
        with GzipFile(filename='', mode='wb', fileobj=file, mtime=0) as stream:
            for r in rows:
                stream.write((json.dumps(r, separators=(',', ':'), allow_nan=False)+'\n').encode())


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    allocation = AUDIT.read(ALLOCATED/'freeze.json')
    composition = AUDIT.read(previous.COMPOSITION)
    noise_summary = AUDIT.read(OLD_NOISE/'summary.json')
    if (allocation['source'], allocation['policy'], allocation['mode'], allocation['rate'], allocation['one_read'],
        allocation['margin']) != (sha(ALLOCATION.__file__), sha(ALLOCATION.policy.__file__), 'visible_protect_all', .25, 1, MARGIN):
        raise ValueError('The archived allocation policy does not match this experiment')
    if noise_summary['composition'] != sha(previous.COMPOSITION) or noise_summary['records'] != sha(OLD_NOISE/'records.json.gz'):
        raise ValueError('The noise comparison references do not match this composition')
    for part in ('training', 'development'):
        if allocation[part] != sha(ALLOCATED/f'{part}.json'):
            raise ValueError('An allocation reference changed')

    args.output.mkdir()
    dev_stream, frozen, split, _, receipts, dev_id = AUDIT.load_run(args.data)
    train_data, _, train_id = AUDIT.RANK.read_split(args.data/'train')
    if receipts != allocation['inputs'] or dev_id != allocation['release'] or train_id != AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0]:
        raise ValueError('The frozen reader or the native train/development data changed')
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    calibration = AUDIT.read(AUDIT.INPUTS['calibration'])
    train = run(SCAN.shared.frame_rows(train_data, reader, calibration), frozen, 'training', None)
    if len(train) != 5629 or sum(len(r['history']) for r in train) != 12953:
        raise ValueError('The training frame or legal-address count changed')
    fit_lock = fit(train, split)
    train_path = args.output/'training.jsonl.gz'
    dump(train_path, train)
    lock_path = args.output/'freeze.json'
    atomic_json(lock_path, {**fit_lock, 'source': sha(__file__), 'training': sha(train_path), 'dataset': train_id,
                            'allocation': sha(ALLOCATED/'freeze.json'), 'composition': sha(previous.COMPOSITION),
                            'inputs': receipts, 'margin': MARGIN, 'read_budget': 1, 'design_rate': .25})
    print('Training policy locked', fit_lock, flush=True)

    dev = run(dev_stream, frozen, 'development', composition, weight=fit_lock['weight'], mode=fit_lock['mode'])
    dev_path = args.output/'development.jsonl.gz'
    dump(dev_path, dev)
    seen = set(split['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen],
              'unseen': [r for r in dev if r['key'][1] not in seen]}
    if [len(v) for v in groups.values()] != [758, 413, 345]:
        raise ValueError('The archived development cohort changed')
    with GzipFile(OLD_NOISE/'records.json.gz') as stream:
        old_noise = indexed(json.load(stream)['records'])
    family = noise_summary['family']+len(groups)*len(noise.SCENARIOS)*(len(selector.ARMS)+1)*len(CONTROLS)
    results = {name: summarize(rows, family, old_noise) for name, rows in groups.items()}
    atomic_json(args.output/'summary.json', {'scope': 'archived_development_address_diagnostic', 'freeze': sha(lock_path),
                                             'development': sha(dev_path), 'dataset': dev_id, 'family': family, 'groups': results})


if __name__ == '__main__':
    main()
