"""Train source-discriminative field likelihoods and a one-read net-correction selector on Frames."""
from collections import Counter

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_switch_channel as prev
from . import edit_closure_frames_switch_evidence as evidence

run, mem, exp = prev.run, prev.mem, prev.exp
FAMILY = prev.FAMILY + 128
MODEL_FILE = 'source-and-selector.joblib'


def build_training(items, imputer, h, index):
    rows, groups = [], [[], [], []]
    for frame, anchor, _, local in items('rank_fit'):
        pub, past, turn = frame.original[0]
        if not any(l.action == 'switch_frame' for l in pub.links):
            continue
        fresh, _ = mem.new_frame(frame, anchor, local, imputer, h)
        case = prev.prepare(frame, fresh, local, imputer, h, index)
        sample = prev.training_address(case)
        label = run.base.prev.native.target(turn, pub)
        real = run.base.prev.native.read_log(past, sample)
        part = run.partition(pub.key[0])
        e = prev.Example(fresh, case, anchor, sample, label, real, part)
        b, blocks = evidence.design(case)
        ids = case[1]
        target = ids.index(label[1][case[2]])
        chosen = (ids.index(sample[0]), sample[1])
        alphabet = sorted(set(h[0][-1].get(sample[1], ((),))))
        noisy = alphabet[exp.seed(('direct-source-replacement', pub.key)) % len(alphabet)]
        for obs, val, weight in ((None, None, .5), (chosen, real, .375), (chosen, noisy, .125)):
            groups[part].append((b, blocks, obs, val, target, weight))
        rows.append((e, (b, blocks)))
    return rows, groups


def route(case, heads, anchor, design=None):
    model, router = heads
    p, opts = evidence.probes(case, evidence.design(case) if design is None else design, model)
    q, gain = prev.choose(router, prev.route_features(opts, anchor), anchor)
    return q, gain, p, opts


def fit(rows, groups, h):
    statistics, routed, records = Counter(), [], []
    for k in range(3):
        model = evidence.fit([g for j, block in enumerate(groups) if j != k for g in block])
        print('Cross-fitting source fold', k, flush=True)
        for e, design in rows:
            if e.part != k:
                continue
            pub, ids, i, _, start, *_ = e.case
            truth = e.label[1][i]
            prior, opts = evidence.probes(e.case, design, model)
            net = {q: prev.exact_net(e, q, a, h) for q, a in opts.items()}
            feature = prev.route_features(opts, e.anchor)
            routed.append((k, pub.key, e.anchor, feature, net))
            best = max(net, key=net.get)
            n_positive = sum(v > net[e.anchor] + 1e-12 for q, v in net.items() if q != e.anchor)
            n_negative = sum(v < net[e.anchor] - 1e-12 for q, v in net.items() if q != e.anchor)
            statistics.update({'positive_alternatives': n_positive, 'negative_alternatives': n_negative,
                               'equal_alternatives': len(net) - 1 - n_positive - n_negative})
            records.append({'key': pub.key, 'fold': k, 'truth': truth, 'start': start,
                'public_map': ids[int(prior.argmax())], 'public_true_mass': float(prior[ids.index(truth)]),
                'start_address': e.anchor, 'best_address': best, 'old_net': net[e.anchor],
                'best_net': net[best], 'worst_net': min(net.values()),
                'gate_opportunity': any(x.design['can_change'] for x in opts.values())})
    keyed = {tuple(r['key']): r for r in records}
    for k in range(3):
        router = prev.fit_route([r for r in routed if r[0] != k])
        for part, key, anchor, x, net in routed:
            if part == k:
                q, pred = prev.choose(router, x, anchor)
                keyed[key].update({'chosen': q, 'chosen_net': net[q], 'route_forecast': pred})
    model = evidence.fit([g for block in groups for g in block])
    heads = model, prev.fit_route(routed)
    changed = sum(route(e.case, heads, e.anchor, design)[0] != e.anchor for e, design in rows)
    return heads, int(changed), records, {k: int(v) for k, v in statistics.items()}


def main():
    args = prev.arguments()
    h, split, _, items = mem.environment(args)
    blob = prev.snap.PARENT / 'imputer-and-control.joblib'
    assert sha(blob) == run.base.prev.read_json(prev.snap.PARENT / 'freeze.json')['heads']
    imp, matched = joblib.load(blob)
    h = matched, *h[1:]
    index = exp.field.lexicon(h[0][-1])
    rows, groups = build_training(items, imp, h, index)
    assert len({e.case[0].key for e, _ in rows}) == len(rows)
    assert {e.case[0].key[0] for e, _ in rows} <= set(split['dialogues']['rank_fit'])
    print('Collected', len(rows), 'training switch references', flush=True)
    heads, changed, records, counts = fit(rows, groups, h)
    with atomic_binary(args.output / MODEL_FILE, replace=False) as out:
        joblib.dump(heads, out, compress=3)
    records_file = args.output / 'switch-crossfit.json'
    atomic_json(records_file, records)
    receipt = {'heads': sha(args.output / MODEL_FILE), 'training_examples': sha(records_file),
               'runner': sha(__file__), 'model': sha(evidence.__file__), 'upstream': sha(prev.__file__),
               'imputer': sha(blob), 'source_margin': .25, 'state_margin': .02, 'read_margin': .30,
               'noise': .25, 'family': FAMILY, 'fit_dialogues': len(split['dialogues']['rank_fit']),
               'switches': len(records), 'scorable': sum(r['truth'] != 0 for r in records),
               'fit_route_changes': changed, **counts}
    for which in ('old', 'best', 'chosen'):
        vals = [r[which + '_net'] for r in records]
        receipt[which + '_gains'] = sum(x for x in vals if x > 0)
        receipt[which + '_harms'] = -sum(x for x in vals if x < 0)
    atomic_json(args.output / 'freeze.json', receipt)
    print('Frozen', receipt, flush=True)


if __name__ == '__main__':
    main()
