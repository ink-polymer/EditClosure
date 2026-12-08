"""Controlled one-read replay with the same public source prior for all decoders."""

from collections import Counter, defaultdict
from itertools import tee

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_referring as run
from .results.edit_closure_frames_lineage_20261206.verify import exact_check
from .results.edit_closure_frames_referring_20261206 import focus_prior, paired_exchange


PARENT = run.PREVIOUS.parent / 'edit_closure_frames_referring_20261206'
FAMILY = 1088
VARIANTS = ('current', 'focus')


def stream_records(records):
    left, right = tee(records)
    focus = iter(focus_prior.focus_rows(left))
    for record in right:
        pub = record[0][0][0]
        if pub.links:
            shadow, _, _, _, here, recent = next(focus)
            if shadow.key != pub.key or here is not record[1]:
                raise ValueError('Public histories are out of order')
        else:
            here, recent = [], []
        yield record, {'current': here, 'focus': recent}
    if next(focus, None) is not None:
        raise ValueError('Unconsumed public history')


def prepare(record, routed, designs, model, heads, policy, turns):
    case, address, prepared, *extra = routed
    pub = case[0]
    fallback, prior, locks, pending = prepared
    if not designs:
        return routed, ([], []), Counter()
    pool, state, ids, _, witnesses = prior
    probabilities = np.stack([model.probabilities(x) for x in designs])
    channel = heads[3]
    scores = np.log(np.maximum(probabilities, np.finfo(float).tiny)) * channel.temperature
    # The learned distribution already includes public witnesses. The
    # existing rules-on decoder adds this unit back when it builds its table.
    for i, frame in witnesses.items():
        scores[i, ids.index(frame)] -= 1.
    updated = pool, state, ids, scores, witnesses
    binding = run.base.engine.binding
    np.testing.assert_allclose(softmax(binding.source_table(updated, True) / channel.temperature,
                                       axis=1), probabilities, rtol=1e-9, atol=1e-13)
    new_locks = {rules: binding.restore(pub, updated, rules=rules) for rules in (True, False)}
    new_refs = new_locks[True][1]
    # Historical experts remain fixed. A nomination made against a displaced
    # incumbent cannot be used as evidence against the newly bound frame.
    valid = [a for a in pending if a.address == address and a.incumbent == new_refs[a.link]
             and 'discourse_probs' not in a.features]
    revised = fallback, updated, new_locks, valid
    rows, queries = run.pointing.public_rows(pub, revised, turns)
    options = run.pointing.options([w for w in queries if w.address == address], probabilities, ids)
    verified = run.pointing.actions(options, policy[1], True).get(address, [])
    revised = run.pointing.attach(revised, address, verified)
    counts = Counter(referenced_frames=1, changed_start_frames=new_refs != locks[True][1],
                     query_candidates=len(options), licensed_candidates=len(verified))
    assert all(a.incumbent == new_refs[a.link] and a.address == address for a in revised[-1])
    return (case, address, revised, *extra), (rows, probabilities), counts


def measure(item, ordering, heads, rank, clean, exhaustive=False):
    (pub, _, turn), q, prep, *_ = item
    if q not in pub.menu:
        raise ValueError('Non-causal read')
    compiled = run.base.engine.compile_one(pub, heads[0], heads[1], heads[3], heads[4], heads[5],
                                          .30, trip=True, prepared=prep, address=q)
    embedding = heads[0][3].pca.transform(pub.embedding[None, :])[0, :8]
    alpha = set(heads[0][-1].get(q[1], ((),)))
    resident = {pub.bank[f].get(q[1], ()) for f in pub.frames}
    groups = run.base.engine.decode.letter_groups(alpha, clean,
                         lambda v: v if exhaustive or v in resident else compiled[1](v))
    branches, matrices = [], []
    for group in groups:
        response = min(group)
        raw = compiled[2](response)
        menus = [run.plans.rank.menu(pub, q, response, raw, compiled[4], heads[2], embedding, rules=r)
                 for r in (True, False)]
        branches.append((group, raw, menus))
        matrices.extend(m.features for m in menus)
    scores = rank.predict_proba(np.concatenate(matrices))[:, 1]
    gold, truth = run.base.prev.native.target(turn, pub)
    sums = defaultdict(lambda: np.zeros((2, 2), dtype=np.int64))
    event = {}
    offset = 0
    for group, raw, menus in branches:
        arms = dict(raw[0])
        arms['fixed_plan'] = raw[1][True][0]
        for rules, menu in zip((True, False), menus, strict=True):
            result, marginal, _ = run.plans.rank.decide(menu, scores[offset:offset+len(menu.plans)])
            offset += len(menu.plans)
            original = prep[2][rules][1]
            refs, why = paired_exchange.exchange(pub, prep[1][2], *ordering, original, result[1], raw[3])
            arms['candidate' if rules else 'rules_off_closed'] = result[0], refs
            if rules:
                arms['matched_marginal'] = marginal[0], refs
                if clean in group:
                    event = {'start': original, 'after': refs, 'target': truth, 'exchange': why}
        for name, out in arms.items():
            sums[name] += run.base.engine.decode.conditional_points(out, q, group, alpha, clean, gold, truth)
    assert offset == len(scores)
    return {'key': pub.key, 'address': q, 'copy_labels': sum(bool(v) for v in truth), 'alphabet': len(alpha),
            'outcomes': {k: v.tolist() for k, v in sums.items()}, 'ablation_prediction_disagreements': {},
            'factual': event}


def paired(rows, previous, name):
    assert all(list(r['key']) == list(p['key']) and list(r['address']) == list(p['address'])
               and r['copy_labels'] == p['copy_labels'] and r['alphabet'] == p['alphabet']
               for r, p in zip(rows, previous, strict=True))
    stack = np.array([[run.base.scores(r, 'candidate'), run.base.scores(p, 'candidate')]
                      for r, p in zip(rows, previous, strict=True)])
    clusters = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in rows]
    return run.base.prev.prior.scorer.stats.comparisons(clusters, stack,
                                            {'metrics': ['state', 'copy_source'], 'controls': [name]}, FAMILY)


def main():
    args = run.plans.source.setup.arguments()
    heads, split, stream, rank = run.inputs(args)
    corpus, _, _, _ = run.base.prev.inputs(args)
    old_lock = run.base.prev.read_json(PARENT / 'freeze.json')
    focus_lock = run.base.prev.read_json(PARENT / 'focus-prior-freeze.json')
    policy_file, focus_file = PARENT / 'referring-heads.joblib', PARENT / 'focus-prior-heads.joblib'
    assert sha(policy_file) == old_lock['head'] and sha(focus_file) == focus_lock['heads']
    assert sha(focus_prior.__file__) == focus_lock['runner']
    assert sha(paired_exchange.__file__) == run.base.prev.read_json(PARENT / 'exchange-lock.json')['runner']
    policy, _ = joblib.load(policy_file)
    models = joblib.load(focus_file)
    training = {k: [] for k in VARIANTS}
    for record, designs in stream_records(stream('rank_fit')):
        routed, _ = run.route(*record, policy, 'all')
        turns = corpus[routed[0][0].key[0]]['turns']
        for k in VARIANTS:
            item, _, _ = prepare(record, routed, designs[k], models[k], heads, policy, turns)
            training[k].append(item)
    matched = {k: run.plans.source.previous.refit_trippy(items, heads) for k, items in training.items()}
    n = len(training['focus'])
    assert n == len(split['roster']['rank_fit'])
    del training
    artifact = args.output / 'matched-heads.joblib'
    with atomic_binary(artifact, replace=False) as out:
        joblib.dump(matched, out, compress=3)
    atomic_json(args.output / 'freeze.json', {'runner':sha(__file__), 'familysize':FAMILY, 'controls': list(VARIANTS),
                'public_prior':sha(focus_file), 'address_policy':sha(policy_file), 'matched_heads':sha(artifact),
                'fit_frames':n, 'fit_dialogues':len(split['dialogues']['rank_fit']), 'source_margin':.25,
                'state_margin':.02, 'address_margin':.30, 'noise':.25, 'reads':1, 'bootstrap':500000,
                'diagnostic_folds':['gate_fit','select'], 'outer_scored':False,
                'prior_history':'frozen public pre-read shadow states; previous three eligible turns'})
    print('Sealed both same-start TripPy fits.', n, flush=True)
    for fold in ('gate_fit','select'):
        rows = {k: [] for k in VARIANTS}
        counts = {k: Counter() for k in VARIANTS}
        previous = run.plans.source.pairs(PARENT, fold+'-exchange-rows.json.gz')
        for index, (rec, designs) in enumerate(stream_records(stream(fold))):
            routed, _ = run.route(*rec, policy, 'all')
            (pub, past, _), q, *_ = routed
            assert list(q) == previous[index]['address'] and list(pub.key) == previous[index]['key']
            clean = run.base.prev.native.read_log(past, q)
            for k in VARIANTS:
                item, ordering, audit = prepare(rec, routed, designs[k], models[k], heads, policy,
                                                corpus[pub.key[0]]['turns'])
                h = matched[k], *heads[1:]
                row = measure(item, ordering, h, rank, clean)
                if audit['licensed_candidates'] or index % 113 == 0:
                    assert measure(item, ordering, h, rank, clean, True) == row
                    counts[k]['exhaustive_frames'] += 1
                counts[k].update(audit)
                rows[k].append(row)
            if (index+1) % 200 == 0:
                print(fold, index+1, flush=True)
        for k in VARIANTS:
            run.base.prev.prior.dev.write_records(args.output / (fold+'-'+k+'-rows.json.gz'), rows[k])
            score = run.base.prev.prior.scorer.score(rows[k], {'roster':{'test':split['roster'][fold]},
                                                              'family':FAMILY, 'bootstrap_draws':500000})
            score.pop('factorial_prediction_change_frames')
            score['stage'] = 'training_partition_'+fold
            exact_check(rows[k], score)
            score['against_previous_candidate'] = paired(rows[k], previous, 'previous')
            if k == 'focus':
                score['against_current_only'] = paired(rows[k], rows['current'], 'current')
            score['audit'] = dict(counts[k])
            atomic_json(args.output / (fold+'-'+k+'-scores.json'),score)
            print(fold,k,score['scores_percent']['candidate'],counts[k],flush=True)


if __name__ == '__main__':
    main()
