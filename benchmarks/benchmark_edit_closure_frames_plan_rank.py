"""Train and evaluate a full-state reranker on the established inner partitions."""

from collections import Counter, defaultdict
from hashlib import sha256

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_value_forms as source
from . import edit_closure_frames_plan_rank as rank


base = source.base
UPSTREAM = source.setup.FROZEN.parent / 'edit_closure_frames_state_delta_20261206'
FAMILY = 832


def load(args):
    corpus, vectors, split, parent = base.prev.inputs(args)
    assert not set(corpus).intersection(parent['split_dialogues']['test'])
    assert not (set(split['dialogues']['gate_fit']) & set(split['dialogues']['select']))
    earlier = source.setup.load_model()
    lock = base.prev.read_json(UPSTREAM / 'value-form-freeze.json')
    blob = UPSTREAM / 'value-form-heads.joblib'
    assert sha(blob) == lock['heads'] and sha(source.__file__) == lock['runner']
    lexicon, matched = joblib.load(blob)
    heads = (matched, *earlier[-1][1:])
    assert [earlier[1][s] for s in ('source_gate','state_gate','read_floor')] == [.25,.02,.30]
    def cases(fold):
        cases = base.prev.confidence.run_cases(corpus, vectors, split['roster'][fold], earlier[0][0])
        return source.transform(source.previous.prepare(cases, corpus, earlier[0]), corpus, earlier, lexicon)
    return heads, split, cases


def compile_inputs(item, heads):
    (pub,past,turn), q, prep, *_ = item
    compiled = base.engine.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],
                                       .30, trip=False, prepared=prep,address=q)
    embedding = heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    return compiled, embedding


def train(cases, heads):
    matrices, labels, weights = [], [], []
    receipt = Counter()
    for item in cases:
        (pub,past,turn), q, *_ = item
        compiled, embedding = compile_inputs(item, heads)
        clean = base.prev.native.read_log(past,q)
        gold, _ = base.prev.native.target(turn,pub)
        alphabet = sorted(set(heads[0][-1].get(q[1], ((),))))
        sample = int.from_bytes(sha256(f'{pub.key}/plan-rank-fit'.encode()).digest()[:8], 'big')
        branches = Counter({clean:.75})
        branches[alphabet[sample % len(alphabet)]] += .25
        for report,mass in branches.items():
            raw = compiled[2](report)
            group = rank.menu(pub,q,report,raw,compiled[4],heads[2],embedding)
            y = np.asarray([{s:c.value for s,c in zip(group.fields,plan) if c.value} == gold
                            for plan in group.plans], dtype=np.uint8)
            assert y.sum() <= 1
            matrices.append(group.features)
            labels.append(y)
            weights.append(np.full(len(y), mass / len(y), dtype=np.float32))
            receipt['branches'] += 1
            receipt['plans'] += len(y)
            receipt['covered_branches'] += int(y.any())
        receipt['frames'] += 1
        if receipt['frames'] % 1000 == 0:
            print('Training frames prepared',receipt['frames'],flush=True)
    print('Fitting',dict(receipt),flush=True)
    return rank.train(matrices, labels, weights), dict(receipt)


def test_row(item, heads, fitted, *, exhaustive=False):
    (pub,past,turn), q, *_ = item
    compiled, embedding = compile_inputs(item,heads)
    clean = base.prev.native.read_log(past,q)
    alpha = set(heads[0][-1].get(q[1],((),)))
    known = {v for f in pub.frames for v in [pub.bank[f].get(q[1],())]}
    groups = base.engine.decode.letter_groups(alpha,clean,lambda v: v if exhaustive or v in known else compiled[1](v))
    branches = []
    matrices = []
    for group in groups:
        report = min(group)
        raw = compiled[2](report)
        menus = [rank.menu(pub,q,report,raw,compiled[4],heads[2],embedding,rules=rules) for rules in (True,False)]
        matrices.extend(m.features for m in menus)
        branches.append((group,menus))
    p = fitted.predict_proba(np.concatenate(matrices))[:,1]
    gold, truth = base.prev.native.target(turn,pub)
    results = defaultdict(lambda:np.zeros((2,2),dtype=np.int64))
    audit = Counter()
    offset = 0
    def hits(out):
        return np.array(base.engine.decode.conditional_points(out,q,group,alpha,clean,gold,truth),dtype=np.int64)
    for group, menus in branches:
        for rules, m in zip((True,False),menus,strict=True):
            probs = p[offset:offset+len(m.plans)]
            offset += len(probs)
            complete, marginal, accepted = rank.decide(m,probs)
            old = m.output(0)
            name = 'candidate' if rules else 'rules_off_closed'
            results[name] += hits(complete)
            results['old_' + name] += hits(old)
            if rules:
                results['matched_marginal'] += hits(marginal)
                # Within a response class exact-state hit sets are nested:
                # empty, reports equal to the paid target, or every report.
                # The componentwise maximum is therefore the response oracle.
                all_hits = np.stack([hits(m.output(i)) for i in range(len(m.plans))])
                results['beam_oracle'] += all_hits.max(axis=0)
                if clean in group:
                    audit['clean_menu_size'] = len(m.plans)
                    audit['clean_accepted'] = int(accepted)
                    old_hit, new_hit = hits(old)[0,0], hits(complete)[0,0]
                    audit['clean_fixed'] = int(new_hit > old_hit)
                    audit['clean_broken'] = int(new_hit < old_hit)
                    audit['clean_joint_differs_from_marginal'] = int(any(
                        c.value != marginal[0][s].value for s,c in complete[0].items()))
    assert offset == len(p)
    return {k:v.tolist() for k,v in results.items()}, dict(audit)


def score(fold, rows, keys):
    scorer = base.prev.prior.scorer
    report = scorer.score(rows, {'roster':{'test':keys},'family':FAMILY,'bootstrap_draws':500000})
    report.pop('factorial_prediction_change_frames')
    names = ('old_candidate','matched_marginal','beam_oracle')
    values = np.array([[base.scores(r,a) for a in ('candidate',*names)] for r in rows])
    clusters = [{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
    report['matched_plan_contrasts'] = scorer.stats.comparisons(clusters,values,
                                    {'metrics':['state','copy_source'],'controls':list(names)},FAMILY)
    report['stage'] = 'training_partition_' + fold
    return report


def main():
    args = source.setup.arguments()
    heads, split, cases = load(args)
    fitted, receipt = train(cases('rank_fit'),heads)
    path = args.output / 'state-plan-ranker.joblib'
    with atomic_binary(path) as f:
        joblib.dump(fitted,f,compress=3)
    atomic_json(args.output/'freeze.json', {'beam':rank.BEAM,'state_floor':.02,'source_floor':.25,
                'family':FAMILY,'parent':sha(UPSTREAM/'value-form-freeze.json'),'head':sha(path),
                'runner':sha(__file__),'model':sha(rank.__file__),'train':receipt,
                'noise':'25% uniform; deterministic one-sample training, exact integration for evaluation'})
    for fold in ('gate_fit','select'):
        old = source.pairs(UPSTREAM,fold+'-value-form-rows.json.gz')
        totals = Counter()
        rows = []
        for item, baseline in zip(cases(fold),old,strict=True):
            assert baseline['key'] == list(item[0][0].key) and baseline['address'] == list(item[1])
            result, audit = test_row(item,heads,fitted)
            for arm in ('candidate','rules_off_closed'):
                assert result['old_'+arm] == baseline['outcomes'][arm]
            new = {**baseline,'outcomes':{**baseline['outcomes'],**result},'plan_rank_audit':audit}
            # Old decision diagnostics describe the parent policy's outputs.
            for key in ('accepted_response_mass','confirmed_challenger_mass','factual_source_rebind','targeted_challenger'):
                new.pop(key,None)
            rows.append(new)
            totals.update(audit)
        report = score(fold,rows,split['roster'][fold])
        report['factual_plan_audit'] = dict(totals)
        atomic_json(args.output/(fold+'-scores.json'),report)
        base.prev.prior.dev.write_records(args.output/(fold+'-rows.json.gz'),rows)
        print(fold,report['scores_percent']['candidate'],totals,flush=True)


if __name__ == '__main__':
    main()
