"""Learn SGD one-read utility from factual returns of a closed terminal decoder."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logsumexp, xlogy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_service_robust as old
from .edit_closure_policy_portfolio import relative_features


rank = old.rank
temporal = rank.previous.temporal
paired, repair = temporal.paired, temporal.repair
RATE, FOLDS, MARGIN = rank.RATE, 4, .015
LEARNED = ('pointwise', 'generic_pair', 'terminal_pair', 'terminal_hurdle', 'terminal_hurdle_guarded')
VETOES = ('nominal_signed_veto', 'nominal_risk_veto', 'nominal_unanimous_veto', 'nominal_pair_risk_veto', 'nominal_confirmation')
METHODS = (*LEARNED, *VETOES)


@dataclass(frozen=True)
class Frame:
    key: tuple
    history: tuple
    generic: np.ndarray
    enriched: np.ndarray
    returns: np.ndarray
    clean: np.ndarray
    constant: tuple


def response_tables(d, p, coefficient, local, pooled):
    """Plan all hypothetical responses with public information only."""
    factors, support = old.schema_backoff(d, local, pooled)
    weights = [[] for _ in p.anchors]
    plans = [[] for _ in p.anchors]
    statistics = [[] for _ in p.anchors]
    baseline = np.asarray([v.argmax() for v in p.posterior])
    for event in rank.events(d, p):
        logp, x = rank.state_features(d, event, factors)
        revised = logp + x @ coefficient
        chosen = int(revised.argmax())
        posterior = np.exp(revised - logsumexp(revised))
        menu_mass = np.exp(logsumexp(logp))
        sorted_scores = np.sort(posterior)
        confidence = posterior[chosen] * menu_mass
        margin = (sorted_scores[-1] - sorted_scores[-2]) * menu_mass if len(posterior) > 1 else confidence
        state = event.states[chosen]
        edits = state != baseline
        statistics[event.field].append((confidence, margin, event.reliability, menu_mass,
                                       float(edits.any()), float(edits.sum()),
                                       float(edits[np.arange(len(state)) != event.paid_slot].any()),
                                       float(state[event.paid_slot] == event.observed), float(chosen != 0)))
        weights[event.field].append(event.mass)
        plans[event.field].append(state)
    profiles, constant = [], []
    for mass, states, raw in zip(weights, plans, statistics, strict=True):
        unique, inv = np.unique(states, axis=0, return_inverse=True)
        path_mass = np.bincount(inv, weights=mass)
        profiles.append([*(np.asarray(mass) @ raw), -float(xlogy(path_mass, path_mass).sum()), float(path_mass.max()),
                         len(unique), len(support)])
        constant.append(tuple(int(v) for v in unique[0]) if len(unique) == 1 else None)
    profiles = np.asarray(profiles)
    return tuple(np.asarray(v) for v in plans), profiles, tuple(constant)


def features(d, p, profiles):
    common = np.column_stack((repair.covariates(p)[0], paired.response_profiles(p), temporal.text_witnesses(p, d)))
    return common, np.column_stack((common, profiles, relative_features(profiles)))


def collect(d, p, coefficient, local, pooled):
    plans, profiles, constant = response_tables(d, p, coefficient, local, pooled)
    generic, enriched = features(d, p, profiles)
    actual, observations = rank.factual(d, p)
    history = tuple((i, t) for i, (t, *_) in p.anchors)
    if any(t > p.turn for _, t in history) or any(y < 2 for y in observations):
        raise ValueError('Illegal read address or factual value')
    correct = [(answers == actual).all(axis=1) for answers in plans]
    point = [(1. - RATE) * r[y - 2] + RATE * r.mean() for r, y in zip(correct, observations, strict=True)]
    clean = [int(r[y - 2]) for r, y in zip(correct, observations, strict=True)]
    return Frame((p.cluster, p.service, p.turn), history, generic, enriched, np.asarray(point), np.asarray(clean), constant)


def fit_queries(rows):
    counts = Counter(r.key[1] for r in rows)
    common, enriched, direction, weights = [], [], [], []
    uniform, unconditional = [], []
    for row in rows:
        m = len(row.history)
        i, j = np.nonzero(~np.eye(m, dtype=bool))
        weight = 1. / counts[row.key[1]]
        common.append(paired.pairs(row.generic, i, j))
        enriched.append(paired.pairs(row.enriched, i, j))
        direction.extend(np.maximum(row.returns[i] - row.returns[j], 0.))
        weights.extend(np.full(len(i), weight / len(i)))
        uniform.extend(np.full(m, weight / m))
        unconditional.extend(row.returns - row.returns.mean())
    x, z, y, w = np.concatenate(common), np.concatenate(enriched), np.asarray(direction), np.asarray(weights)
    # Keep the typical frame weight at one so tree regularization matches both feature sets.
    w *= len(rows) / len(counts)
    point = paired.tree(12, 43).fit(np.concatenate([r.enriched for r in rows]), unconditional,
                                   sample_weight=np.asarray(uniform) * (len(rows) / len(counts)))
    direct = [paired.tree(12, 43).fit(v, y, sample_weight=w) for v in (x, z)]
    win = y > 1e-12
    chance = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=45,
                                            learning_rate=.065, l2_regularization=2., early_stopping=False,
                                            random_state=43).fit(z, win, sample_weight=w)
    amplitude = paired.tree(12, 43).fit(z[win], y[win], sample_weight=w[win])
    return point, *direct, chance, amplitude


def choice(gain, anchor, constant, margin=MARGIN):
    value = np.asarray(gain).copy()
    value[anchor] = 0.
    if constant[anchor] is not None:
        value[[c == constant[anchor] for c in constant]] = 0.
    q = int(np.round(value, 14).argmax())
    return q if value[q] > margin else anchor


def decide(row, anchor, fitted):
    point, generic, terminal, chance, amplitude = fitted
    queries = np.arange(len(row.history))
    fallback = np.full_like(queries, anchor)
    base = point.predict(row.enriched)
    forward, reverse = ((paired.pairs(row.generic, i, j), paired.pairs(row.enriched, i, j))
                        for i, j in ((queries, fallback), (fallback, queries)))
    g, h = [np.clip(m.predict(a), 0., 1.) - np.clip(m.predict(b), 0., 1.)
            for m, a, b in zip((generic, terminal), forward, reverse, strict=True)]
    win, loss = [chance.predict_proba(x)[:, 1] * np.clip(amplitude.predict(x), 0., 1.) for x in (forward[1], reverse[1])]
    values = (base - base[anchor], g, h, win - loss, win - 1.5 * loss)
    return {name: choice(v, anchor, row.constant) for name, v in zip(LEARNED, values, strict=True)}, dict(zip(LEARNED, values, strict=True))


def veto(gain, anchor, nominal):
    """Permit learned evidence to cancel a public-forecast switch to a single other field."""
    values = {k: v[nominal] for k, v in gain.items()}
    signed = values['terminal_hurdle']
    guarded = values['terminal_hurdle_guarded']
    reject = (signed < -MARGIN, guarded < -MARGIN, max(values[k] for k in LEARNED[:-1]) < -MARGIN,
              max(guarded, values['generic_pair']) < -MARGIN, guarded <= MARGIN)
    return {k: anchor if stop else nominal for k, stop in zip(VETOES, reject, strict=True)}


def train_query_models(fitting):
    groups = np.asarray([d.service for d, _ in fitting])
    examples = []
    receipts = []
    for number, (seen, held) in enumerate(GroupKFold(n_splits=FOLDS).split(fitting, groups=groups), 1):
        train = [fitting[j] for j in seen]
        scopes, evaluation = set(map(str, groups[seen])), set(map(str, groups[held]))
        if scopes & evaluation:
            raise ValueError('A calibration fold uses state labels from a held service')
        local = rank.train_relations(train)
        pooled = old.schema_counts(train)
        matrix, _ = old.by_service(train, local)
        coefficient, _ = old.fit(matrix, old.TEMPERATURE)
        for j in held:
            d, p = fitting[j]
            examples.append(collect(d, p, coefficient, local, pooled))
        receipts.append({'fold': number, 'fit_services': sorted(scopes), 'held_services': sorted(evaluation),
                         'fit_frames': len(seen), 'held_frames': len(held)})
        print('Terminal decoder fold', number, 'fit', len(seen), 'held', len(held), 'services', sorted(evaluation), flush=True)
    if len({r.key for r in examples}) != len(examples) or len(examples) != len(fitting):
        raise ValueError('Out-of-fold utility labels duplicated or omitted a frame')
    return fit_queries(examples), receipts


def run(paths):
    lock, calibration, archived = map(rank.load, (paths.reader_freeze, paths.calibration, paths.robust))
    inputs = {key: sha(getattr(paths, key)) for key in ('reader', 'reader_freeze', 'calibration', 'robust')}
    if (archived['source'] != sha(old.__file__) or lock['model'] != inputs['reader']
            or calibration['implementation'] != sha(rank.slot.__file__)
            or any(archived['inputs'][k] != inputs[k] for k in ('reader', 'reader_freeze', 'calibration'))
            or archived['rate'] != RATE):
        raise ValueError('Expected the frozen SGD reader, decoder and acquisition baseline')
    reader = joblib.load(paths.reader)
    train, dev = [rank.read_split(paths.data / split) for split in ('train', 'dev')]
    left, right = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if left & right or left | right != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('The original train/dev data changed or overlap')

    def frames(part):
        for d, edits in rank.plans(part[0], reader['hasher'], reader['reader']):
            program = rank.retention.decoder(d, edits, calibration)
            for p in rank.slot.snapshots(d, program, calibration['floor'], history=True):
                yield d, p

    fitting = list(frames(train))
    if len(fitting) != lock['frames'][0]:
        raise ValueError('The supervision roster changed')
    models, folds = train_query_models(fitting)
    local, pooled = rank.train_relations(fitting), old.schema_counts(fitting)
    coefficient = np.asarray(archived['fit']['robust']['weights'])
    reference = {tuple(r['key']): r for r in archived['records']}
    rows = []
    for d, p in frames(dev):
        row = collect(d, p, coefficient, local, pooled)
        prior = reference.pop(row.key)
        if list(map(list, row.history)) != prior['history'] or len(row.history) < 2:
            raise ValueError('A legal development address changed')
        np.testing.assert_allclose(row.returns, np.asarray(prior['scores'])[:, -1], rtol=0., atol=1e-12)
        np.testing.assert_array_equal(row.clean, np.asarray(prior['clean'])[:, -1])
        anchor = prior['fixed']
        nominal = prior['selected']['agreement']
        selected, gain = decide(row, anchor, models)
        selected.update(veto(gain, anchor, nominal))
        controls = {'old_strongest': prior['archive_scores']['refit_pair_hurdle'],
                    'previous_agreement': row.returns[prior['selected']['agreement']],
                    'previous_terminal': row.returns[prior['selected']['robust_schema']],
                    **{k: row.returns[v] for k, v in prior['shared_choices'].items()}}
        rows.append({'key': row.key, 'history': row.history, 'constant': row.constant, 'anchor': anchor, 'nominal': nominal,
                     'selected': selected, 'predicted_gain': {k: g.tolist() for k, g in gain.items()}, 'expected': row.returns.tolist(),
                     'clean': row.clean.tolist(), 'controls': {k: float(v) for k, v in controls.items()}})
    if reference or len(rows) != lock['frames'][1]:
        raise ValueError('The original development frame set changed')
    for m in METHODS:
        print(m, 'development %', 100. * np.mean([r['expected'][r['selected'][m]] for r in rows]),
              'switches', sum(r['anchor'] != r['selected'][m] for r in rows), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': inputs, 'rate': RATE, 'margin': MARGIN,
                               'folds': folds, 'reader_training_services': archived['reader_training_services'],
                               'training_frames': len(fitting), 'methods': METHODS, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'reader', 'reader_freeze', 'calibration', 'robust', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
