"""Fit a terminal-field/value channel and route reads by net post-gate source corrections."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_offer_list as old
from . import edit_closure_frames_switch_channel as channel


run, mem, exp, snap = old.run, old.mem, old.exp, old.snap
PARENT = old.PARENT.parent / 'edit_closure_frames_offer_list_20261206'
ENGINE = run.base.engine
NATIVE = old.NATIVE
FAMILY = 1856


def arguments():
    parser = ArgumentParser(description=__doc__)
    for k in ('archive', 'weights', 'cache', 'output'):
        parser.add_argument('--' + k, type=Path, required=True)
    return parser.parse_args()


def prepare(frame, fresh, local, imputer, h, index):
    pub = frame.original[0][0]
    pos = [i for i, link in enumerate(pub.links) if link.action == 'switch_frame']
    if not pos:
        return None
    i, = pos
    rebuilt, prep = fresh.original[0][0], fresh.original[2]
    ids = list(prep[1][2])
    prior = frame.ordering[1][i]
    fields = channel.fields(pub, rebuilt, prep, prior, local, i, exp.field.mentions(pub, index), h[0][-1])
    history = channel.history_priors(pub, local, fields, imputer)
    return pub, ids, i, prior, prep[2][True][1][i], fields, history


def training_address(case):
    pub, ids, _, prior, _, fields, history = case
    weights = []
    for q in pub.menu:
        f, s = q
        d = fields[s]
        kind = 1 + 5 * d.tags['explicit'] + 3 * d.tags['visible'] + d.tags['previous'] + d.tags['recent']
        weights.append((.1 + np.sqrt(prior[ids.index(f)])) * kind * (1.1 - .5 * history[q].max()))
    gen = np.random.default_rng(exp.seed(('switch-value-fit', pub.key)))
    return pub.menu[gen.choice(len(weights), p=np.asarray(weights) / sum(weights))]


def replace_switch(pub, q, report, prep, raw, probe, i, h):
    common, paired, post, original_eligible = raw
    k = probe.field.column(report)
    posterior = probe.posterior[k]
    stored = post[3].copy()
    stored[i] = h[3].temperature * np.log(np.maximum(posterior, 1e-300))
    if i in post[4]:
        stored[i, probe.ids.index(post[4][i])] -= 1.
    post = *post[:3], stored, post[4]
    common = dict(common)
    paired = dict(paired)
    for rules, arm in ((True, 'rules_on_independent'), (False, 'rules_off_independent')):
        common[arm] = ENGINE.models.decode(pub, post, rules=rules, closed=False)
        fixed = paired[rules][0]
        proposal = ENGINE.binding.restore(pub, post, rules=rules)
        modest = (fixed[0] if ENGINE.switch.pure_switch(pub) and fixed[1] == (0,) else
                  ENGINE.witness.hold_snapshot(pub, post, proposal[0], fixed[1], rules))
        paired[rules] = fixed, proposal, modest
    if 'trippy_mpnet' in common:
        state, _ = common['trippy_mpnet']
        common['trippy_mpnet'] = state, tuple(probe.ids[j] for j in stored.argmax(axis=1))
    eligible = [(a, g) for a, g in original_eligible if a.link != i]
    if probe.delta[k] > .25:
        winner = int(probe.predicted[k])
        eligible.append((ENGINE.Alternative(i, winner, prep[2][True][1][i], q, tuple(report), 1., {}),
                         float(probe.delta[k])))
    return common, paired, post, eligible


def signatures(compiled, pub, q, sensors, probe, clean, alphabet, exhaustive=False):
    literals = {pub.current.get(q[1], ()), pub.mentions.get(q[1], ()), pub.recent.get(q[1], ()),
                *(b.get(q[1], ()) for b in pub.bank.values())}
    def signature(v):
        return (v if v in literals else compiled[1](v), tuple(s.test.hit(v) for s in sensors), probe.field.column(v))
    return ENGINE.decode.letter_groups(alphabet, clean, (lambda v: v) if exhaustive else signature)


@dataclass
class Example:
    frame: object
    case: tuple
    anchor: tuple
    sample: tuple
    label: tuple
    real: tuple
    part: int


def exact_net(row, q, probe, h):
    pub, _, i, _, start, _, _ = row.case
    truth = row.label[1][i]
    if not truth or not any(probe.delta) or (start != truth and truth not in probe.predicted):
        return 0.
    raw_item = exp.at(row.frame, q)
    past = raw_item[0][1]
    clean = run.base.prev.native.read_log(past, q)
    alphabet = set(h[0][-1].get(q[1], ((),)))
    clean_index = probe.field.column(clean)
    if not ENGINE.switch.pure_switch(pub):
        hits = (probe.predicted == truth).astype(float)
        return .75 * hits[clean_index] + .25 * (probe.field.noise @ hits) - (start == truth)
    compiled, _ = run.plans.compile_inputs(raw_item, h)
    new_pub = raw_item[0][0]
    result = 0.
    for group in signatures(compiled, new_pub, q, (), probe, clean, alphabet):
        value = min(group)
        k = probe.field.column(value)
        if probe.delta[k] <= .25 or (start != truth and probe.predicted[k] != truth):
            continue
        raw = replace_switch(new_pub, q, value, raw_item[2], compiled[2](value), probe, i, h)
        _, refs = run.plans.rank.incumbent(new_pub, q, value, raw, raw_item[2][1], raw[3], h[2], True)
        net = int(refs[i] == truth) - int(start == truth)
        result += net * (.75 * (clean in group) + .25 * len(group & alphabet) / len(alphabet))
    return result


def route_features(options, anchor):
    origin = options[anchor]
    return {q: {**b.design, 'anchor_value': origin.value, 'advantage': b.value - origin.value,
                'anchor_can_change': origin.design['can_change'], 'same_field': q[1] == anchor[1],
                'same_offer': q[0] == anchor[0]} for q, b in options.items()}


def fit_route(groups):
    xs, ys, weights = [], [], []
    for _, _, anchor, x, actual in groups:
        for q, d in x.items():
            if q != anchor:
                xs.append(d)
                ys.append(actual[q] - actual[anchor] - d['advantage'])
                weights.append(1 / (len(x) - 1))
    vec = DictVectorizer()
    reg = Ridge(alpha=3., solver='lsqr').fit(vec.fit_transform(xs), ys, sample_weight=weights)
    return vec, reg


def choose(router, x, anchor):
    possible = [q for q, v in x.items() if q != anchor and (v['can_change'] or v['anchor_can_change'])]
    if not possible:
        return anchor, 0.
    vec, reg = router
    pred = reg.predict(vec.transform([x[q] for q in possible])) + [x[q]['advantage'] for q in possible]
    idx = int(pred.argmax())
    return (possible[idx] if pred[idx] > .30 else anchor), float(pred[idx])


def fit_all(rows, h):
    folds = set(range(3))
    group_rows = [[] for _ in folds]
    for e in rows:
        for s, field in e.case[5].items():
            group_rows[e.part].append((field.rows, field.column(e.label[0].get(s, ()))))
    target_heads = {}
    def target_for(parts):
        key = tuple(sorted(parts))
        if key not in target_heads:
            target_heads[key] = run.pointing.discourse.fit_ranker([r for k in key for r in group_rows[k]])
        return target_heads[key]
    def heads_for(parts):
        mixes = []
        for e in rows:
            if e.part not in parts:
                continue
            f, s = e.sample
            learn = target_for(parts - {e.part})
            desc = e.case[5][s]
            t = learn.probabilities(desc.rows)
            dist = e.case[6][e.sample]
            target = e.label[1][e.case[2]]
            j = desc.column(e.real)
            x = channel.mixing_features(desc, s, dist, t, f == target)
            mixes.append((x, dist[j], t[j]))
        return target_for(parts), channel.fit_mixing(mixes)
    held = [heads_for(folds - {k}) for k in range(3)]
    full = heads_for(folds)
    training = []
    counts = Counter()
    oracle = 0.
    support = set()
    for e in rows:
        options = channel.probes(e.case, *held[e.part])
        net = {q: exact_net(e, q, probe, h) for q, probe in options.items()}
        x = route_features(options, e.anchor)
        training.append((e.part, e.case[0].key, e.anchor, x, net))
        delta = max(net.values()) - net[e.anchor]
        oracle += delta
        if delta > 1e-12:
            support.add(e.case[0].key[0])
        counts['gate_opportunity_frames'] += any(probe.design['can_change'] for probe in options.values())
        counts['oracle_over_floor'] += delta > .30
        for q, val in net.items():
            if q != e.anchor:
                counts['positive' if val > net[e.anchor] + 1e-12 else
                       'negative' if val < net[e.anchor] - 1e-12 else 'unchanged'] += 1
    actual_cv = 0.
    for k in range(3):
        router = fit_route([r for r in training if r[0] != k])
        for part, _, anchor, x, net in training:
            if part == k:
                q, _ = choose(router, x, anchor)
                actual_cv += net[q] - net[anchor]
                counts['cv_switches'] += q != anchor
    return (*full, fit_route(training)), {**counts, 'train_switch_links': len(rows),
            'train_dialogues': len({r.case[0].key[0] for r in rows}), 'terminal_field_labels': sum(map(len, group_rows)),
            'calibration_paid_fields': len(rows), 'sampled_true_source': sum(r.sample[0] == r.label[1][r.case[2]] for r in rows),
            'oracle_net_hits': oracle, 'positive_oracle_dialogues': len(support), 'cv_net_hits': actual_cv}


def main():
    args = arguments()
    h, split, _, items = mem.environment(args)
    blob = snap.PARENT / 'imputer-and-control.joblib'
    assert sha(blob) == run.base.prev.read_json(snap.PARENT / 'freeze.json')['heads']
    imputer, matched = joblib.load(blob)
    h = matched, *h[1:]
    index = exp.field.lexicon(h[0][-1])
    rows = []
    for frame, q, _, local in items('rank_fit'):
        pub, past, turn = frame.original[0]
        if not any(l.action == 'switch_frame' for l in pub.links):
            continue
        fresh, _ = mem.new_frame(frame, q, local, imputer, h)
        case = prepare(frame, fresh, local, imputer, h, index)
        sample = training_address(case)
        rows.append(Example(fresh, case, q, sample, run.base.prev.native.target(turn, pub),
                            run.base.prev.native.read_log(past, sample), run.partition(pub.key[0])))
    print('Collected', len(rows), flush=True)
    heads, receipt = fit_all(rows, h)
    fitted = args.output / 'target-channel-route.joblib'
    with atomic_binary(fitted, replace=False) as f:
        joblib.dump(heads, f, compress=3)
    fit_switches = sum(choose(heads[2], route_features(channel.probes(e.case, *heads[:2]), e.anchor), e.anchor)[0] != e.anchor for e in rows)
    atomic_json(args.output / 'freeze.json', {'implementation': sha(channel.__file__), 'runner': sha(__file__),
                'heads': sha(fitted), 'imputer': sha(blob), 'parent': sha(PARENT / 'freeze.json'),
                'fit': receipt, 'full_fit_route_changes': fit_switches, 'fit_dialogues': len(split['dialogues']['rank_fit']),
                'source_margin': .25, 'state_margin': .02, 'read_margin': .30, 'noise': .25, 'family': FAMILY})
    print('Frozen', receipt, 'final training schedule changes', fit_switches, flush=True)


if __name__ == '__main__':
    main()
