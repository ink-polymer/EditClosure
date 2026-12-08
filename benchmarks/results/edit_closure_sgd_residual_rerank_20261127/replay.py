"""Test a selective single-slot reranker with the original SGD reader and read budget."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from benchmarks import edit_closure_sgd_evidence as evidence
from benchmarks.results.edit_closure_sgd_composed_acquisition_20261127 import candidate_expansion as expansion
from benchmarks.results.edit_closure_sgd_composed_acquisition_20261127 import replay as original, verify
from experiments.io import atomic_json, sha


AUDIT, SCAN = original.AUDIT, original.SCAN
BASE, PEERS, EPS = original.BASE, original.PEERS, original.EPS
DESIGNS = ('posterior', 'evidence')
GATES = ((original.MARGIN, .05), (.05, .025), (.15, .01))
ARMS = {f'{design}_{i+1}': (design, margin, harm) for design in DESIGNS
        for i, (margin, harm) in enumerate(GATES)}
SCENARIOS = tuple(original.noise.SCENARIOS)
LOCKED = 'training_selected'


@dataclass(frozen=True)
class Read:
    table: np.ndarray
    response: np.ndarray
    candidate: np.ndarray
    inputs: np.ndarray
    posterior_columns: int


@dataclass(frozen=True)
class Frame:
    key: tuple
    history: list
    anchors: dict
    menus: dict
    label: int
    observed: list


def log(p):
    return np.log(np.maximum(p, 1e-14))


def slot_features(d, p, s, before, after):
    kinds = AUDIT.RANK.slot.slot_type(d.domains[s])
    probabilities = p.posterior[s]
    return np.column_stack((log(probabilities[before]), log(probabilities[after]),
                            before==0, after==0, before==1, after==1,
                            np.full(len(after), probabilities.max()),
                            *(np.full(len(after), kinds==k) for k in ('numeric', 'boolean', 'enum'))))


def build_menu(d, p, q, menu, table, protected, cues, bindings):
    table = np.asarray(table)
    width = len(table)
    paid, (stamp, *_) = p.anchors[q]
    options = expansion.expand(menu.states, table, p.posterior, protected)
    pairs = [(y, int(c)) for y, values in enumerate(options) for c in np.unique(values) if c != table[y]]
    response, candidate = np.asarray(pairs, dtype=int).reshape(-1, 2).T
    old = table[response]
    before, after = menu.states[old], menu.states[candidate]
    changed = before != after
    slot = changed.argmax(axis=1)
    indexes = np.arange(len(candidate))
    value, alternate = before[indexes, slot], after[indexes, slot]
    if not np.all(changed.sum(axis=1)==1) or any(np.any(slot==i) for i in protected):
        raise ValueError('A rerank option changed more than one slot or touched a frozen edit')
    hist = np.broadcast_to([1./width, 1./(1.+p.turn-stamp), 1./(1.+len(p.anchors))], (len(candidate), 3))
    joint = menu.noisy_joint/menu.noisy_joint.sum(axis=1, keepdims=True)
    masses = np.column_stack((log(joint[response, old]), log(joint[response, candidate]),
                              log(menu.conditional[response, old]), log(menu.conditional[response, candidate]),
                              log(menu.prior[old]), log(menu.prior[candidate]),
                              menu.clean_weight[response], slot==paid, before[:, paid]==response+2,
                              after[:, paid]==response+2, np.count_nonzero(before>0, axis=1), hist))
    # A slot name or schema ID never enters the fitted model.
    per_slot = np.empty((len(candidate), 10))
    lexical = np.empty((len(candidate), 14))
    for s in np.unique(slot):
        mask = slot==s
        b, a = value[mask], alternate[mask]
        per_slot[mask] = slot_features(d, p, s, b, a)
        public_binding = bindings.get(s, -1)
        prior_address = next((t for i, (t, *_) in p.anchors if i==s), -1)
        lexical[mask] = np.column_stack((cues[s][b], cues[s][a], b==public_binding, a==public_binding,
                                         np.full(mask.sum(), prior_address>=0), menu.witnessed[response[mask]]))
    design = np.column_stack((masses, per_slot, lexical))
    if not np.all(np.isfinite(design)):
        raise ValueError('The fitted features must be finite')
    return Read(table, response, candidate, design, masses.shape[1]+per_slot.shape[1])


def public(d, p, fixed, r):
    binding, _ = AUDIT.CAL.archive.witness.terminal_bindings(d, p.turn, only_requests=True)
    cues = evidence.public_evidence(d, p.turn)
    carrier = original.compose.CARRIER.policy.carrier_evidence(d, p.turn)['committed_replace']
    pref = original.compose.replay.policy.preference_edits(d, p.turn)['fill_blank']
    if (carrier, pref) != (original.previous.cue(r, 'carrier'), original.previous.cue(r, 'preference')):
        raise ValueError('The frozen public updates differ from the reference')
    protected = carrier.keys() | pref.keys()
    use = set(r['anchors'].values())
    result = {}
    for q, menu in enumerate(AUDIT.budget.decode.branches(d, p, *fixed[:2])):
        if q in use:
            if len(menu.states)!=r['state_count'] or len(menu.noisy_joint)!=len(r['composed'][q]):
                raise ValueError('A reranker changed the original state grid or response alphabet')
            result[q] = build_menu(d, p, q, menu, r['composed'][q], protected, cues, binding)
    if result.keys()!=use:
        raise ValueError('A frozen policy picked an unavailable read')
    return result


def collect(stream, fixed, book):
    rows = []
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        r = book.pop(key)
        history = [[i, t] for i, (t, *_) in p.anchors]
        if r['history']!=history or any(t>p.turn for _, t in history):
            raise ValueError('The candidate cannot access a future or incompatible field')
        masked = SCAN.shared.masked(d, p.turn)
        menus = public(masked, p, fixed, r)
        if len(rows)<3:
            blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                           for t in d.turns))
            duplicate = public(SCAN.shared.masked(blank, p.turn), p, fixed, r)
            for q, m in menus.items():
                for field in ('table', 'response', 'candidate', 'inputs'):
                    np.testing.assert_array_equal(getattr(m, field), getattr(duplicate[q], field))
        # The reference state and factual receipts enter only in scoring and fitting.
        state, factual = AUDIT.RANK.factual(d, p)
        idx = int(np.ravel_multi_index(state, tuple(map(len, d.domains))))
        observed = [v-2 for v in factual]
        if r['target']!=idx or r['observed']!=observed:
            raise ValueError('The original factual trace changed')
        for q, menu in menus.items():
            if original.score(menu.table, idx, observed[q])!=r['payoff'][q]:
                raise ValueError('The stored reference response table scores differ')
        rows.append(Frame(key, history, r['anchors'], menus, idx, observed))
    if book:
        raise ValueError('Some original frames were omitted during feature extraction')
    return rows


def learning_data(frames):
    """All arms use the same service-balanced, channel-weighted candidate labels."""
    x, y, weights, names = [], [], [], []
    for f in frames:
        q = f.anchors[BASE]
        m = f.menus[q]
        if not len(m.response):
            continue
        response_weight = .25/len(m.table)+.75*(m.response==f.observed[q])
        count = np.bincount(m.response, minlength=len(m.table))
        w = response_weight/count[m.response]
        loss = (m.candidate==f.label).astype(int)-(m.table[m.response]==f.label).astype(int)
        x.append(m.inputs)
        y.append(loss)
        weights.append(w)
        names.extend([f.key[1]]*len(w))
    _, services = np.unique(names, return_inverse=True)
    w = np.concatenate(weights)
    adjusted = w/np.bincount(services, weights=w)[services]
    return np.concatenate(x), np.concatenate(y), adjusted/adjusted.mean()


def fit(frames):
    x, y, weights = learning_data(frames)
    first = next(iter(frames[0].menus.values()))
    models = {}
    for name in DESIGNS:
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=40,
                                               early_stopping=False, l2_regularization=2., random_state=17)
        keep = first.posterior_columns if name=='posterior' else x.shape[1]
        model.fit(x[:, :keep], y, sample_weight=weights)
        if not np.array_equal(model.classes_, [-1, 0, 1]):
            raise ValueError('A training fold omitted an error transition class')
        models[name] = model
    return models, {'frames': len(frames), 'labels': len(y), 'classes': np.bincount(y+1, minlength=3).tolist(),
                    'services': sorted({f.key[1] for f in frames})}


def compile_tables(frames, models):
    menus = [m for f in frames for m in f.menus.values()]
    all_rows = np.concatenate([m.inputs for m in menus])
    panel = {k: model.predict_proba(all_rows[:, :model.n_features_in_]) for k, model in models.items()}
    cursor = 0
    tables = []
    for m in menus:
        stop = cursor+len(m.response)
        variants = {BASE: m.table.tolist()}
        for name, (k, margin, risk) in ARMS.items():
            p = panel[k][cursor:stop]
            gain = p[:, 2]-p[:, 0]
            eligible = np.flatnonzero((gain>margin) & (p[:, 0]<=risk))
            chosen = m.table.copy()
            for row in eligible[np.argsort(gain[eligible], kind='stable')]:
                chosen[m.response[row]] = m.candidate[row]
            variants[name] = chosen.tolist()
        tables.append(variants)
        cursor = stop
    if cursor != len(all_rows):
        raise ValueError('The predicted gain rows were not consumed exactly once')
    plans = iter(tables)
    return [{q: next(plans) for q in f.menus} for f in frames]


def score(frames, planned):
    out = []
    for f, plan in zip(frames, planned, strict=True):
        values = {m: {a: original.score(t, f.label, f.observed[q]) for a, t in plan[q].items()}
                  for m, q in f.anchors.items()}
        out.append({'key': list(f.key), 'menu': f.history, 'anchors': f.anchors, 'label': f.label,
                    'received': f.observed, 'plans': plan, 'payoff': values})
    return out


def effects(rows, candidates):
    old = np.asarray([r['payoff'][BASE][BASE] for r in rows])
    out = {}
    for name in candidates:
        new = np.asarray([r['payoff'][BASE][name] for r in rows])
        delta = original.expect(new, 'iid25')-original.expect(old, 'iid25')
        out[name] = {'iid25_gain_pp': float(100*delta.mean()), 'clean_repairs': int(np.sum(new[:, 0]>old[:, 0])),
                     'clean_losses': int(np.sum(new[:, 0]<old[:, 0])), 'changed_payoff_frames': int(np.count_nonzero(delta))}
    return out


def crossfit(train, split):
    folds, out = [], []
    for fold in split['folds']:
        p = set(fold['services'])
        fitting = [r for r in train if r.key[1] not in p]
        held = [r for r in train if r.key[1] in p]
        if len(held)!=fold['original_frames']:
            raise ValueError('The original cross-service fold changed')
        models, fit_counts = fit(fitting)
        measured = score(held, compile_tables(held, models))
        metrics = effects(measured, ARMS)
        print('Held services', sorted(p), metrics, flush=True)
        folds.append({'held': sorted(p), 'frames': len(held), 'fit': fit_counts, 'effects': metrics})
        out.extend(measured)
    if len(original.indexed(out))!=len(train):
        raise ValueError('Each training frame must have exactly one cross-fitted prediction')
    total = effects(out, ARMS)
    eligible = [m for m in ARMS if total[m]['iid25_gain_pp']>EPS and total[m]['clean_losses']==0
                and all(f['effects'][m]['iid25_gain_pp']>=-EPS for f in folds)]
    selected = max(eligible, key=lambda m: total[m]['iid25_gain_pp'], default=BASE)
    return {'selected': selected, 'admitted': eligible, 'folds': folds, 'effects': total}, out


def summarize(rows, mode, family):
    arms = (*ARMS, LOCKED)
    spec = [(s, a, peer, matched) for s in SCENARIOS for a in arms
            for peer, matched in [(BASE, False), *((m, x) for m in PEERS for x in (False, True))]]
    changes = []
    def accuracy(anchor, arm, scenario):
        return original.expect(np.asarray([r['payoff'][anchor][arm] for r in rows]), scenario)

    for s, a, peer, matched in spec:
        chosen = mode if a==LOCKED else a
        changes.append(accuracy(BASE, chosen, s)-accuracy(peer, chosen if matched else BASE, s))
    differences = np.column_stack(changes)
    differences[np.abs(differences)<EPS] = 0.
    intervals, n = AUDIT.REPLAY.archive.intervals(rows, differences, family)
    names = [f'{s}/{arm}/{"matched_" if matched else "fixed_"}{peer}' for s, arm, peer, matched in spec]
    return {'frames': len(rows), 'dialogues': n, 'effects': effects(rows, ARMS),
            'comparisons': dict(zip(names, intervals.tolist(), strict=True)),
            'accuracy_pct': {s: {a: float(100*accuracy(BASE, mode if a==LOCKED else a, s).mean())
                                 for a in (BASE, *arms)} for s in SCENARIOS}}


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('data', 'run', 'output'):
        parser.add_argument('--'+field, required=True, type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    read = AUDIT.read
    train_path, dev_path = (root/f'{s}.jsonl.gz' for s in ('training', 'development'))
    lock_path, summary_path = root/'freeze.json', root/'summary.json'
    source, prior = read(lock_path), read(summary_path)
    if (sha(train_path), sha(dev_path), sha(lock_path)) != (source['training'], prior['development'], prior['freeze']):
        raise ValueError('The reranker needs the exact frozen candidate replay')
    args.output.mkdir()
    train_raw, _, ident = AUDIT.RANK.read_split(args.data/'train')
    dev, frozen, split, _, checks, dev_ident = AUDIT.load_run(args.data)
    if checks!=source['inputs'] or (ident, dev_ident)!=(source['dataset'], prior['dataset']):
        raise ValueError('The original reader or the dataset changed')
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    train = collect(SCAN.shared.frame_rows(train_raw, reader, read(AUDIT.INPUTS['calibration'])), frozen,
                    original.indexed(verify.load(train_path)))
    fit_report, held = crossfit(train, split)
    mode = fit_report['selected']
    models, receipt = fit(train)
    train_replay = args.output/'training_predictions.json'
    atomic_json(train_replay, held)
    fitted = args.output/'models.joblib'
    joblib.dump(models, fitted, compress=3)
    frozen_fit = args.output/'freeze.json'
    atomic_json(frozen_fit, {**fit_report, 'source': sha(__file__), 'original_lock': sha(lock_path),
                             'training_predictions': sha(train_replay), 'model': sha(fitted), 'refit': receipt,
                             'gates': GATES, 'read_budget': 1, 'design_rate': .25,
                             'selection': 'positive IID25 pooled, no clean losses, no negative held-service fold'})
    print('Frozen from training', mode, fit_report['effects'], flush=True)

    frames = collect(dev, frozen, original.indexed(verify.load(dev_path)))
    dev_rows = score(frames, compile_tables(frames, joblib.load(fitted)))
    dev_replay = args.output/'development_predictions.json'
    atomic_json(dev_replay, dev_rows)
    known = set(split['seen_services'])
    cohorts = {'all': dev_rows, 'seen': [r for r in dev_rows if r['key'][1] in known],
               'unseen': [r for r in dev_rows if r['key'][1] not in known]}
    if [len(rows) for rows in cohorts.values()]!=[758, 413, 345]:
        raise ValueError('The original development service cuts changed')
    expansion_report = read(root.parent/'expansion.json')
    if expansion_report['development_source'] != sha(dev_path) or expansion_report['training_source'] != sha(train_path):
        raise ValueError('The earlier hypothesis family used a different train or development set')
    family = expansion_report['family']+len(cohorts)*len(SCENARIOS)*(len(ARMS)+1)*(1+2*len(PEERS))
    atomic_json(args.output/'summary.json', {'scope': 'archived_development', 'freeze': sha(frozen_fit),
                                             'development': sha(dev_replay), 'family': family,
                                             'groups': {name: summarize(rows, mode, family) for name, rows in cohorts.items()}})


if __name__=='__main__':
    main()
