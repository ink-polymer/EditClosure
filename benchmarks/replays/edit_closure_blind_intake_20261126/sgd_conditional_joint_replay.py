"""Fit and screen an address-and-response-conditioned closed decoder on old training."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_conditional_joint as policy
from experiments.io import atomic_json, sha
from . import sgd_flight_recap_replay as recap
from . import sgd_flight_route_frontier as route
from .verify_sgd_room_ownership import branches


BASE, FLIGHT = recap.BASE, recap.FLIGHT
RECENT = FLIGHT.ROOT/'sgd-flight-recap-20261202'
ANCHOR = 'frozen_recap'
SAME_DECODER = ('same_decoder_fixed_read', *BASE.SHARED.values())
MODES = policy.MODES


@dataclass
class Corpus:
    rows: list
    x: np.ndarray
    state: np.ndarray
    lengths: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    folds: np.ndarray

    @property
    def offsets(self):
        return np.r_[0, np.cumsum(self.lengths)]


def candidate_facts(d, visible, turn, history, configuration, recap_mode):
    _, plans = recap.evidence(d, visible, turn, history, configuration)
    return plans[recap_mode]


def prepare(visible, public, closed, anchors, protected, grid):
    seen = policy.mentions(visible, public.turn)
    return [policy.compile_address(visible, public, q, grid, table, before, protected, seen)
            for q, (table, before) in enumerate(zip(closed, anchors, strict=True))]


def source(data, configuration, recap_mode):
    runtime, selection, _, _, old_mode = configuration
    _, fixed, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
    split, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
    earlier = route.SOURCE/'training.jsonl.gz'
    extra = RECENT/'training-single.jsonl.gz'
    freeze = FLIGHT.READ(RECENT/'freeze.json')
    if (FLIGHT.READ(route.SOURCE/'freeze.json')['training']['trace'] != sha(earlier)
            or freeze['training']['single'] != sha(extra) or freeze['selected'] != recap_mode
            or freeze['source'] != sha(recap.__file__) or freeze['policy'] != sha(recap.recap.__file__)
            or freeze['base'] != sha(route.SOURCE/'freeze.json')):
        raise ValueError('The existing decoder and training references were not locked')
    records = {tuple(r['key']): r for r in BASE.carrier.load(earlier)}
    improved = {tuple(r['key']): r for r in BASE.carrier.load(extra)}
    lookup = {s: i for i, fold in enumerate(cuts['folds']) for s in fold['services']}
    lineage, count = {}, Counter()
    for d, prefix in BASE.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        fold = lookup[prefix.service]
        if lineage.setdefault(key[0], fold) != fold:
            raise ValueError('An original training dialogue crosses service folds')
        old = records.pop(key)
        history = old['history']
        visible = BASE.STUDY.ORIG.SCAN.shared.masked(d, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        if history != [[i, x[0]] for i, x in public.anchors]:
            raise ValueError('The original single-read menu changed')
        selected = candidate_facts(d, visible, prefix.turn, history, configuration, recap_mode)
        base, raw = BASE.REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
        dims = tuple(map(len, visible.domains))
        grid = BASE.state_grid(dims)
        codes = [np.ravel_multi_index(t.T, dims) for t in raw]
        before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR])
                  for i in range(len(history))]
        protected = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier')
                     | BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
        incumbent, closed = BASE.policy.compose(visible, prefix.turn, history, grid, codes, before,
                                                 protected, base, selection, selected)
        candidates = prepare(visible, public, closed, before, protected, grid)
        target, actual = BASE.STUDY.AUDIT.RANK.factual(d, prefix)
        value = np.ravel_multi_index(target, dims)
        earlier = old['scores'][old_mode]
        if key in improved:
            receipt = improved.pop(key)
            if receipt['incumbent'] != incumbent or receipt['scores'][recap.EXTENDED] != earlier:
                raise ValueError('The earlier recap proof changed')
            earlier = receipt['scores'][recap_mode]
        if incumbent != old['choices'][old_mode] or earlier != [
                BASE.STUDY.ORIG.score(t, value, y-2) for t, y in zip(closed, actual, strict=True)]:
            raise ValueError(f'The earlier one-read baseline did not reproduce at {key}')
        count[fold] += 1
        if sum(count.values()) % 1000 == 0:
            print('Prepared training frames:', sum(count.values()), flush=True)
        yield key, fold, history, incumbent, candidates, value, actual
    if records or improved or any(count[i] != f['original_frames'] for i, f in enumerate(cuts['folds'])):
        raise ValueError('The original four-fold training roster did not reproduce')


def corpus(stream):
    rows, features, states, lengths, targets, weights, folds = [], [], [], [], [], [], []
    for key, fold, menu, incumbent, addresses, gold, actual in stream:
        windows = []
        for (options, prior), observed in zip(addresses, actual, strict=True):
            begin = len(lengths)
            for y, branch in enumerate(options, 2):
                hits = np.flatnonzero(branch.states == gold)
                if len(hits) > 1:
                    raise ValueError('A training response repeated the same terminal option')
                lengths.append(len(branch.states))
                features.append(branch.features)
                states.append(branch.states)
                targets.append(int(hits[0]) if len(hits) else len(branch.states)-1)
                weights.append((.75*(observed == y) + .25/len(prior))/len(addresses))
                folds.append(fold)
            windows.append((begin, len(lengths), prior.tolist(), observed-2))
        rows.append({'key': key, 'fold': fold, 'history': menu, 'incumbent': incumbent, 'windows': windows})
    return Corpus(rows, np.concatenate(features), np.concatenate(states), np.asarray(lengths),
                  np.asarray(targets), np.asarray(weights), np.asarray(folds))


def crossfit(bank):
    result = np.full(len(bank.state), np.nan)
    parameters = []
    for fold in sorted(set(bank.folds.tolist())):
        held = bank.folds == fold
        use = np.repeat(~held, bank.lengths)
        theta = policy.fit(bank.x[use], bank.lengths[~held], bank.target[~held], bank.weights[~held].copy())
        val = np.repeat(held, bank.lengths)
        sizes = bank.lengths[held]
        result[val] = policy.distribution(bank.x[val], np.r_[0, np.cumsum(sizes[:-1])], theta)[0]
        parameters.append({'held_fold': fold, 'training_branches': int((~held).sum()),
                           'held_branches': int(held.sum()), 'weights': theta.tolist()})
        print('Held training fold:', fold, 'branches:', int(held.sum()), flush=True)
    if not np.isfinite(result).all():
        raise ValueError('An original training branch did not receive a held-fold prediction')
    return result, parameters


def evaluate(bank, probability, margin):
    offsets = bank.offsets
    for row in bank.rows:
        panels = {mode: [] for mode in (ANCHOR, *MODES)}
        route_utility = {mode: [] for mode in MODES}
        editions = {}
        for q, (first, end, prior, actual) in enumerate(row['windows']):
            base, revised, strict = [], [], []
            estimates = {mode: [] for mode in MODES}
            for group in range(first, end):
                a, b = offsets[group:group+2]
                prob, states = probability[a:b], bank.state[a:b]
                fixed = policy.decoded(prob, states)
                safe = policy.decoded(prob, states, conservative=True)
                if not row['key'][1].startswith('Flights_'):
                    fixed = safe = 0
                base.append(bank.target[group] == 0)
                revised.append(bank.target[group] == fixed)
                strict.append(bank.target[group] == safe)
                for mode, choice in zip(MODES, (0, fixed, fixed, safe), strict=True):
                    estimates[mode].append(prob[choice])
                if fixed or safe:
                    editions.setdefault(str(q), []).append([group-first, int(fixed), int(safe)])
            for mode, outcomes in zip((ANCHOR, *MODES), (base, base, revised, revised, strict), strict=True):
                panels[mode].append([int(outcomes[actual]), sum(outcomes)/len(outcomes),
                                     int(outcomes[(actual+1) % len(outcomes)])])
            for mode, values in estimates.items():
                route_utility[mode].append(policy.utilities(np.asarray(values), prior))
        q = row['incumbent']
        choices = {m: (q if m == 'repair_fixed' or not row['key'][1].startswith('Flights_') else
                       policy.choose(route_utility[m], q, margin)) for m in MODES}
        yield {'key': row['key'], 'fold': row['fold'], 'history': row['history'], 'incumbent': q,
               'choices': {ANCHOR: q, **choices}, 'scores': panels, 'branch_change_indices': editions,
               'public_utility': route_utility}


def effects(rows, mode):
    base, candidate = [], []
    all_address_regressions = 0
    for row in rows:
        q, p = row['incumbent'], row['choices'][mode]
        old, new = (route.expected(row['scores'][m]) for m in (ANCHOR, mode))
        all_address_regressions += int((new[:, 0] < old[:, 0]).sum())
        base.append(old[q])
        candidate.append(new[p])
    delta = np.asarray(candidate) - np.asarray(base)
    return {'frames': len(rows), 'clean_repairs': int((delta[:, 0] > policy.EPS).sum()),
            'clean_regressions': int((delta[:, 0] < -policy.EPS).sum()),
            'all_address_clean_regressions': all_address_regressions,
            'switched_reads': sum(r['incumbent'] != r['choices'][mode] for r in rows),
            'delta_pp': dict(zip(policy.CHANNELS, (100.*delta.mean(axis=0)).tolist(), strict=True))}


def collect_development(data, configuration, recap_mode):
    runtime, selection, _, _, prior_mode = configuration
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    before = FLIGHT.READ(route.SOURCE/'development.json')
    parent = FLIGHT.READ(RECENT/'development.json')
    file = route.SOURCE/'updated-predictions.jsonl.gz'
    base_file = FLIGHT.STRICT_PATH/'predictions.jsonl.gz'
    recap_file = RECENT/'development.jsonl.gz'
    if (before['updated_predictions'] != sha(file) or parent['predictions'] != sha(recap_file)
            or parent['freeze'] != sha(RECENT/'freeze.json') or before['paired'] != sha(route.SOURCE/'paired.jsonl.gz')
            or FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets'] != assets
            or FLIGHT.READ(FLIGHT.STRICT_PATH/'development.json')['predictions'] != sha(base_file)):
        raise ValueError('The original old development source or closure changed')
    old = {tuple(r['key']): r['arms'] for r in BASE.carrier.load(base_file)}
    changes = {tuple(r['key']): r['modes'] for r in BASE.carrier.load(file)}
    recap_changed = {tuple(r['key']): r['arms'] for r in BASE.carrier.load(recap_file)}
    flights = [d for d in dialogues if d.service.startswith('Flights_')]
    menu = {k: r['addresses'] for k, r in roster.items() if k[1].startswith('Flights_')}
    pending = {k: {'history': a} for k, a in menu.items()}
    models = BASE.NATIVE.load_models(data)
    pairs = {}
    for frame, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(flights, pending, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        visible = BASE.NATIVE.witness.shared.previous.masked(d, turn)
        public = replace(prefix, fields=(), reference=())
        legal = menu[key]
        chosen = candidate_facts(d, visible, turn, legal, configuration, recap_mode)
        base, original = BASE.REPLAY.parent.response_tables(visible, public, models.request, runtime, legal)
        plan, grid, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
        if plan['history'] != legal:
            raise ValueError('The development legal menu changed')
        dims = tuple(map(len, visible.domains))
        tables = [np.ravel_multi_index(t.T, dims) for t in original]
        anchors, _ = BASE.UPDATES.unread.compile_tables(
            visible, {**plan, 'anchors': dict(enumerate(range(len(legal))))}, turn)
        initial = [np.asarray(anchors[i][runtime['unread_mode']]) for i in range(len(legal))]
        protected = plan['carrier'] | plan['preference']
        q, closed = BASE.policy.compose(visible, turn, legal, grid, tables, initial, protected, base, selection, chosen)
        candidates = prepare(visible, public, closed, initial, protected, grid)
        receipt = recap_changed.get(key, changes.get(key, {}).get(prior_mode, old[key]))
        picks = {m: legal.index(receipt[m]['reads'][0]) for m in (BASE.CANDIDATE, *SAME_DECODER)}
        if q != picks[BASE.CANDIDATE] or any(
                branches(receipt[m], legal[i], dims) != dict(enumerate(map(tuple, grid[closed[i]]), 2))
                for m, i in picks.items()):
            raise ValueError('An original development arm did not reproduce')
        target = np.ravel_multi_index(d.turns[turn].reference, dims)
        observed = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in legal]
        pairs[key] = picks
        yield (key, -1, legal, q, candidates, target, observed), pairs
    if pending or pairs.keys() != menu.keys():
        raise ValueError('A development flight frame was skipped')


def development(data, bank, configuration, recap_mode, mode):
    # Fit the only reported variant on the same fixed original training set.
    theta = policy.fit(bank.x, bank.lengths, bank.target, bank.weights.copy())
    collected = list(collect_development(data, configuration, recap_mode))
    data_bank = corpus(row for row, _ in collected)
    picks = collected[-1][1]
    prob, _, _ = policy.distribution(data_bank.x, data_bank.offsets[:-1], theta)
    rows = list(evaluate(data_bank, prob, configuration[1].margin))
    by_key = {r['key']: r for r in rows}
    tree = FLIGHT.READ(RECENT/'development.json')
    release = list(BASE.carrier.load(route.SOURCE/'paired.jsonl.gz'))
    # A second aggregate shows the change where the policy is active, under identical controls.
    family = tree['family'] + 2*sum(len(block['methods']) for block in release)
    report = {}
    for block in release:
        channel = block['channel']
        names = (ANCHOR, *block['methods'][1:])
        panel = {'all': [], 'Flights': []}
        for record in block['values']:
            key = tuple(record['key'])
            previous = record['points'][configuration[-1]]
            row = by_key.get(key)
            if row is None:
                panel['all'].append((key, [previous[0], *previous]))
                continue
            index = policy.CHANNELS.index(channel)
            old = route.expected(row['scores'][ANCHOR])[:, index]
            new = route.expected(row['scores'][mode])[:, index]
            fixed = picks[key]
            if abs(old[fixed[BASE.CANDIDATE]]-previous[0]) > policy.EPS:
                raise ValueError('The selected recap baseline score changed')
            result = [new[row['choices'][mode]], old[fixed[BASE.CANDIDATE]], *previous[1:]]
            for name in SAME_DECODER:
                i = block['methods'].index(name)
                if abs(old[fixed[name]]-previous[i]) > policy.EPS:
                    raise ValueError('A shared control score changed')
                result[i+1] = new[fixed[name]]
            panel['all'].append((key, result))
            panel['Flights'].append((key, result))
        report[channel] = {label: BASE.carrier.native.contrast(*zip(*entries), names, family)
                           for label, entries in panel.items()}
    return rows, {'family': family, 'comparisons': report, 'mode': mode,
                  'flight_effects': effects(rows, mode), 'fit_weights': theta.tolist()}


def run(data, output, training_only):
    output.mkdir()
    configuration = route.load_configuration()
    recap_mode = FLIGHT.READ(RECENT/'freeze.json')['selected']
    bank = corpus(source(data, configuration, recap_mode))
    probability, parameters = crossfit(bank)
    rows = list(evaluate(bank, probability, configuration[1].margin))
    fit = {m: effects(rows, m) for m in MODES}
    folds = [{m: effects([r for r in rows if r['fold'] == k], m) for m in MODES}
             for k in sorted(set(bank.folds.tolist()))]
    admitted = [m for m, v in fit.items() if v['clean_repairs'] and not (
        v['clean_regressions'] or v['all_address_clean_regressions'])
        and v['delta_pp']['iid25'] > policy.EPS and all(f[m]['delta_pp']['iid25'] >= -policy.EPS for f in folds)]
    selected = max(admitted, key=lambda m: (fit[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    ledger = output/'training.jsonl.gz'
    FLIGHT.DUMP(ledger, rows)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
                         'base': sha(RECENT/'freeze.json'), 'margin': configuration[1].margin, 'trace': sha(ledger),
                         'candidate_states': len(bank.state), 'response_groups': len(bank.lengths), 'parameters': parameters,
                         'training': fit, 'folds': folds, 'admitted': admitted, 'selected': selected})
    print('Training selected:', selected, fit, flush=True)
    if not training_only:
        diagnostic = selected if selected else 'joint_conservative'
        scored, report = development(data, bank, configuration, recap_mode, diagnostic)
        path = output/'development.jsonl.gz'
        FLIGHT.DUMP(path, scored)
        atomic_json(output/'development.json', {'freeze': sha(freeze), 'trace': sha(path),
                         'stage': 'archived_development', 'admitted': selected is not None, **report})
        print('Development:', report['flight_effects'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--training-only', action='store_true')
    args = parser.parse_args()
    run(args.data, args.output, args.training_only)
