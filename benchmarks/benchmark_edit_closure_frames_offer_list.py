"""Frozen read, learned list of referents, one common predicate, matched source heads."""

from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_frames_snapshot_choice as snap
from . import edit_closure_frames_offer_list as lists


run, mem, shared, exp = snap.run, snap.mem, snap.shared, snap.exp
PARENT = snap.PARENT.parent / 'edit_closure_frames_snapshot_choice_20261206'
FAMILY = 1728
NATIVE = ('candidate', 'fixed_plan', 'rules_on_independent', 'trippy_mpnet')
EXTRA = {'public_list_only': 'candidate', 'original_start_paid': 'candidate',
         'matched_marginal_gate': 'candidate', 'matched_marginal_map': 'candidate'}


def training(args):
    _, split, stream, _ = run.inputs(args)
    blocks = [[] for _ in range(3)]
    grouped = []
    for pub, turn, ids, _, _, design in shared.focus_prior.focus_rows(stream('rank_fit')):
        y = run.base.prev.native.target(turn, pub)[1]
        part = run.partition(pub.key[0])
        blocks[part].extend((x, ids.index(v)) for x, v in zip(design, y, strict=True))
        pos = [i for i, l in enumerate(pub.links) if l.action == 'request_compare']
        if len(pos) > 1:
            grouped.append((pub.key, part, ids, [design[i] for i in pos], [y[i] for i in pos]))
    held = [run.pointing.discourse.fit_ranker([r for i, b in enumerate(blocks) if i != k for r in b])
            for k in range(3)]
    rows = [(key, list(ids), [held[k].probabilities(x) for x in design], y)
            for key, k, ids, design, y in grouped]
    return rows, split


def outputs(model, start, seed, choice, indices, column, report, witnesses, temperature, ids):
    prior = model.prior
    post = prior
    independent = prior.copy()
    if choice is not None:
        _, sensor, possibilities = choice
        hit = sensor.test.hit(report)
        post = possibilities[int(hit)]
        i = indices.index(sensor.test.link)
        independent[i] = exp.field.posterior(prior[i], column, sensor.factor(hit))
    ptr = np.log(np.maximum(independent, 1e-300))
    for i, pos in enumerate(indices):
        if pos in witnesses:
            ptr[i, ids.index(witnesses[pos])] -= 1 / temperature
    return {'candidate': lists.gated(post, seed, before=prior), 'fixed_plan': seed,
            'rules_on_independent': independent.argmax(axis=1), 'trippy_mpnet': ptr.argmax(axis=1),
            'public_list_only': seed, 'original_start_paid': lists.gated(post, start, before=prior),
            'matched_marginal_gate': lists.gated(post, seed, before=prior, distinct=False),
            'matched_marginal_map': post.argmax(axis=1)}


def compare_frame(frame, q, sensors, h, rank, clean, old, weights, exhaustive=False):
    item = frame.original
    (pub, _, turn), address, prep, *_ = item
    assert q == address and list(q) == old['address'] and list(pub.key) == old['key']
    pos = [i for i, l in enumerate(pub.links) if l.action == 'request_compare']
    ids = list(prep[1][2])
    assert ids == sorted(ids) and ids[0] == 0
    truth = run.base.prev.native.target(turn, pub)[1]
    y = np.array([ids.index(truth[i]) for i in pos])
    start = np.array([ids.index(prep[2][True][1][i]) for i in pos])
    model = lists.OfferList(frame.ordering[1][pos], weights)
    seed = lists.gated(model.prior, start)
    column = ids.index(q[0])
    choice = lists.choose_predicate(model, seed, pos, sensors, column)
    compiled = run.base.engine.compile_one(pub, h[0], h[1], h[3], h[4], h[5], .30,
                                           trip=True, prepared=prep, address=q)
    embedding = h[0][3].pca.transform(pub.embedding[None, :])[0, :8]
    alphabet = set(h[0][-1].get(q[1], ((),)))
    labels = np.array(truth)
    old_source = defaultdict(lambda: np.zeros(2, dtype=int))
    total = defaultdict(lambda: np.zeros(2, dtype=int))
    checks = Counter(frames=1, references=int(sum(y != 0)), predicates=int(choice is not None),
                     public_changed_links=int((seed != start).sum()))
    cluster_metrics = defaultdict(float)
    for group in exp.groups(compiled, pub, q, clean, alphabet, sensors, exhaustive):
        val = min(group)
        raw, _ = exp.amend(pub, q, val, compiled[2](val), prep, frame.ordering[1], sensors, h)
        menu = run.plans.rank.menu(pub, q, val, raw, prep[1], h[2], embedding, rules=True)
        best, _, _ = run.plans.rank.decide(menu, rank.predict_proba(menu.features)[:, 1])
        refs, _ = shared.paired_exchange.exchange(pub, ids, *frame.ordering, prep[2][True][1], best[1], raw[3])
        baseline = {'candidate': refs, 'fixed_plan': prep[2][True][1],
                    **{k: raw[0][k][1] for k in NATIVE[2:]}}
        predictions = outputs(model, start, seed, choice, pos, column, val, prep[1][4], h[3].temperature, ids)
        factor = np.array([int(clean in group), len(alphabet & group)])
        mass = .75 * factor[0] + .25 * factor[1] / len(alphabet)
        for arm, pred in baseline.items():
            old_source[arm] += factor * np.sum((np.asarray(pred) == labels) & (labels != 0))
        for arm, local in predictions.items():
            refs = np.array(baseline[EXTRA.get(arm, arm)])
            refs[pos] = [ids[j] for j in local]
            total[arm] += factor * np.sum((refs == labels) & (labels != 0))
        selected = predictions['candidate']
        cluster_metrics['paid_changed_links'] += mass * np.sum(seed != selected)
        ax = np.asarray(start)
        for name, pred in (('old_start', ax), ('public_list', seed), ('paid_list', selected)):
            cluster_metrics[name + '_source_hits'] += mass * np.sum((pred == y) & (y != 0))
            # Matching positive IDs as a multiset removes the order of indistinguishable stubs.
            cluster_metrics[name + '_unordered_hits'] += mass * (Counter(pred[pred != 0]) & Counter(y[y != 0])).total()
    out = {k: [list(x) for x in v] for k, v in old['outcomes'].items()}
    for arm, counts in old_source.items():
        assert counts.tolist() == [v[1] for v in out[arm]], (pub.key, arm, counts, out[arm])
    for arm, counts in total.items():
        base = old['outcomes'][EXTRA.get(arm, arm)]
        out[arm] = [[base[i][0], int(counts[i])] for i in (0, 1)]
    return {**old, 'outcomes': out}, checks, dict(cluster_metrics)


def main():
    args = run.plans.source.setup.arguments()
    rows, split = training(args)
    weights = lists.fit(rows)
    f = snap.PARENT / 'imputer-and-control.joblib'
    original = shared.run.base.prev.read_json(snap.PARENT / 'freeze.json')
    assert sha(f) == original['heads']
    fit_audit = {'groups': len(rows), 'dialogues': len({r[0][0] for r in rows}),
                 'crossfit_folds': 3, 'fit_roster_dialogues': len(split['dialogues']['rank_fit']),
                 'historical_links': sum(sum(bool(y) for y in r[3]) for r in rows)}
    atomic_json(args.output / 'freeze.json', {'weights': dict(zip(lists.COMPONENTS, weights, strict=True)),
                'fit': fit_audit, 'source': sha(lists.__file__), 'runner': sha(__file__),
                'parent': sha(PARENT / 'freeze.json'), 'imputer': sha(f), 'family': FAMILY,
                'read_budget': 1, 'read_floor': .30, 'source_floor': .25, 'state_floor': .02, 'noise': .25})
    print('Frozen', fit_audit, weights, flush=True)
    h, second_split, rank, items = mem.environment(args)
    assert split == second_split
    imputer, matched = joblib.load(f)
    h = matched, *h[1:]
    for fold in ('gate_fit', 'select'):
        archive = run.plans.source.pairs(PARENT, fold + '-rows.json.gz')
        results, details = [], []
        counts = Counter()
        for previous, (frame, q, sensors, local) in zip(archive, items(fold), strict=True):
            pub, past, _ = frame.original[0]
            assert previous['key'] == list(pub.key) and previous['address'] == list(q)
            if sum(l.action == 'request_compare' for l in pub.links) < 2:
                outcomes = previous['outcomes']
                row = {**previous, 'outcomes': {**outcomes, **{a: outcomes[b] for a, b in EXTRA.items()}}}
            else:
                fresh, _ = mem.new_frame(frame, q, local, imputer, h)
                clean = run.base.prev.native.read_log(past, q)
                row, cnt, stats = compare_frame(fresh, q, sensors, h, rank, clean, previous, weights)
                if counts['frames'] % 6 == 0 or stats['paid_changed_links'] > 0:
                    direct, _, check = compare_frame(fresh, q, sensors, h, rank, clean, previous, weights, True)
                    assert direct['outcomes'] == row['outcomes']
                    np.testing.assert_allclose([check[k] for k in stats], list(stats.values()), atol=1e-10)
                    counts['singleton_checked'] += 1
                counts.update(cnt)
                details.append({'key': list(pub.key), **cnt, **stats})
            results.append(row)
        assert [r['key'] for r in results] == split['roster'][fold]
        names = [*NATIVE, *EXTRA, 'previous_candidate', 'previous_locked', 'previous_independent', 'previous_trip']
        v = np.asarray([[*(run.base.scores(r, k) for k in names[:-4]),
                         *(run.base.scores(a, k) for k in NATIVE)] for r, a in zip(results, archive, strict=True)])
        units = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in results]
        contrasts = run.base.prev.prior.scorer.stats.comparisons(units, v,
                           {'metrics': ['state', 'copy_source'], 'controls': names[1:]}, FAMILY)
        run.base.prev.prior.dev.write_records(args.output / (fold + '-rows.json.gz'), results)
        totals = np.array([len(results), sum(r['copy_labels'] for r in results)])
        atomic_json(args.output / (fold + '-scores.json'), {'comparisons': contrasts, 'audit': dict(counts),
                    'rates_pct': dict(zip(names, (100 * v.sum(axis=0) / totals).tolist(), strict=True)),
                    'denominators': totals.tolist(), 'targeted_frames': details})
        print(fold, counts, contrasts['copy_source']['comparisons']['fixed_plan'], flush=True)


if __name__ == '__main__':
    main()
