"""Paired actual-vs-public one-read replay on every frame in the original fitting partition."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path
import pickle

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_frames_balanced_channel as training
from . import benchmark_edit_closure_frames_snapshot_choice as snapshot
from . import edit_closure_fresh_dialogue_gate as stats

base = training.base
memory = snapshot.mem.memory
ARMS = ('candidate', 'fixed_plan', 'rules_on_independent', 'trippy_mpnet')
FAMILY = 5056


def records(archive):
    with gzip.open(archive, 'rb') as stream:
        while stream.peek(1):
            yield pickle.load(stream)


def fit_memory(cache, roster):
    blocks = [[], [], []]
    keys = []
    for frame, q, _, local in records(cache):
        pub, past, _ = frame.original[0]
        keys.append(list(pub.key))
        vals, design = memory.candidate(pub, q, *local)
        real = base.run.base.prev.native.read_log(past, q)
        label = vals.index(real) if real in vals else len(vals) - 1
        blocks[base.run.partition(pub.key[0])].append((design, label))
    if keys != roster:
        raise ValueError('Training input cache does not match the registered roster in order')
    fit = snapshot.mem.run.pointing.discourse.fit_ranker
    return {k:fit([r for j,rows in enumerate(blocks) if j!=k for r in rows]) for k in range(3)}


def estimate(pub, q, local, imputer):
    values, design = memory.candidate(pub, q, *local)
    probs = imputer.probabilities(design)
    best = int(probs.argmax())
    used = 0 if values[best] is None or probs[best] - probs[0] <= .02 else best
    return values[used], float(probs[used])


def plans(pub, q, value, prep, frame, compiled, sensors, heads, reader, embedding, head):
    choices, raw = snapshot.branch(pub,q,value,prep,frame.ordering,compiled,sensors,heads,reader,embedding,True)
    p = head.predict_proba(np.asarray(choices.x,dtype=np.float32)) if choices.x else []
    chosen, _ = snapshot.decide(choices, p)
    return {'candidate':(chosen,choices.refs), 'fixed_plan':raw[1][True][0],
            'rules_on_independent':raw[0]['rules_on_independent'], 'trippy_mpnet':raw[0]['trippy_mpnet']}


def count(plan, q, value, target):
    slots, refs = plan
    gold, sources = target
    state = {s:(value if q==(choice.frame,s) else choice.value) for s,choice in slots.items()}
    full = {s:v for s,v in state.items() if v}
    hits = [bool(y) and y==z for y,z in zip(sources,refs,strict=True)]
    return [int(full==gold), sum(hits)], full, tuple(refs)


def score(frame, q, sensors, local, heads, fitted, reader, snapshot_head, public_estimator, *, exhaustive=False):
    source, past, turn = frame.original[0]
    guess, confidence = estimate(source,q,local,public_estimator)
    # The frozen end-to-end tracker is identical under the two interventions.
    fresh, _ = snapshot.mem.new_frame(frame,q,local,fitted,heads)
    (pub, _, _), committed, prep, *_ = fresh.original
    assert committed == q
    compiled = base.ENGINE.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],
                                       .30,trip=True,prepared=prep,address=q)
    embed = heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    target = base.run.base.prev.native.target(turn,pub)
    actual = base.run.base.prev.native.read_log(past,q)
    alpha = set(heads[0][-1].get(q[1],((),)))
    values = alpha | {actual,guess}
    literals = {v for v in (pub.current.get(q[1],()),pub.mentions.get(q[1],()),pub.recent.get(q[1],()),
                            *(b.get(q[1],()) for b in pub.bank.values()),
                            *(o.value for o in prep[1][0].get(q[1],())))}
    # A factual or simulated read always gets its own decode, independently of the uniform replay.
    def signature(v):
        if exhaustive or v in literals or v in (actual,guess):
            return 'literal',v
        return 'signature',compiled[1](v),tuple(s.test.hit(v) for s in sensors)
    groups = defaultdict(set)
    for v in sorted(values):
        groups[signature(v)].add(v)
    uniform = {arm:np.zeros(2,dtype=np.int64) for arm in ARMS}
    factual = {}
    for group in groups.values():
        val = min(group)
        decoded = plans(pub,q,val,prep,fresh,compiled,sensors,heads,reader,embed,snapshot_head)
        for arm,plan in decoded.items():
            _, n = base.ENGINE.decode.conditional_points(plan,q,group,alpha,actual,*target)
            uniform[arm] += n
            if val == actual or val == guess:
                hit, state, refs = count(plan,q,val,target)
                factual[arm,val] = hit, state, refs
    branches = {}
    for arm in ARMS:
        a, sa, ra = factual[arm,actual]
        b, sb, rb = factual[arm,guess]
        branches[arm] = dict(actual=a, simulated=b, uniform=uniform[arm].tolist(), changed_state=sa!=sb,
                             changed_labeled_sources=sum(bool(y) and i!=j for y,i,j in zip(target[1],ra,rb,strict=True)))
    fixed = prep[2][True][1]
    assert branches['fixed_plan']['changed_labeled_sources']==0
    return dict(key=pub.key,fold=base.run.partition(pub.key[0]),q=q,labels=sum(bool(s) for s in target[1]),
                source_errors_at_start=sum(bool(s) and s!=i for s,i in zip(target[1],fixed,strict=True)),
                raw_matches=source.bank[q[0]].get(q[1],())==actual,
                frozen_imputer_matches=pub.bank[q[0]].get(q[1],())==actual,
                crossfit_matches=guess==actual,confidence=confidence,alphabet=len(alpha),branches=branches,
                actions=[l.action for l in pub.links])


def compare(rows):
    units = [dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in rows]
    x, prices = [], []
    for r in rows:
        a = []
        b = []
        diffs = []
        for arm in ARMS:
            cells = r['branches'][arm]
            uniform = .25*np.array(cells['uniform'])/r['alphabet']
            a.append(.75*np.array(cells['actual']) + uniform)
            b.append(.75*np.array(cells['simulated']) + uniform)
            diffs.append(.75*(np.array(cells['actual'])-cells['simulated']))
        x.append([*a,b[0]])
        prices.append([*diffs,np.zeros(2)])
    # Under a common replacement event and symbol, its entire paired difference cancels.
    xr = np.asarray(x)
    pr = np.asarray(prices)
    metric = ['state','copy_source']
    main = stats.comparisons(units,xr,dict(metrics=metric,controls=[*ARMS[1:],'simulated_candidate']),FAMILY)
    changes = stats.comparisons(units,pr,dict(metrics=metric,controls=[*ARMS[1:],'zero']),FAMILY)
    return dict(actual=main,increment_vs_simulated=changes)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('archive','weights','cache','output','inputs'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    root = args.output
    registry = snapshot.PARENT/'freeze.json'
    baseline = json.loads(registry.read_text())
    prev = snapshot.PARENT.parent/'edit_closure_frames_list_membership_20261206/rank-fit.json'
    identity = json.loads(prev.read_text())
    assert (sha(args.archive),sha(args.cache/'dstc9-250.npz')) == (identity['archive'],identity['mpnet_cache'])
    blob = base.old.PARENT/'snapshot-head.joblib'
    assert sha(blob)==json.loads((blob.parent/'freeze.json').read_text())['model']
    atomic_json(root/'protocol.json',dict(runner=sha(__file__),states=sha(blob),memory=sha(registry),
        inputs=sha(args.inputs),archive=sha(args.archive),reader=identity['mpnet_cache'],scope='All rank_fit frames',
        primary='Actual noisy read vs same-address cross-fitted public report under the same replacement draw.',
        frozen_system='registered snapshot-choice candidate with inherited shared field tests, controls and public imputation',
        family=FAMILY,draws=500000,thresholds=identity['thresholds'],arms=ARMS))
    h,split,reader,_,imputer = training.inputs(args)
    assert sha(snapshot.PARENT/'imputer-and-control.joblib')==baseline['heads']
    assert all(set(split['dialogues']['rank_fit']).isdisjoint(v) for k,v in split['dialogues'].items() if k!='rank_fit')
    estimators = fit_memory(args.inputs,split['roster']['rank_fit'])
    snapshot_head = joblib.load(blob)
    rows = []
    for n,(frame,q,sensors,local) in enumerate(records(args.inputs)):
        fold = base.run.partition(frame.original[0][0].key[0])
        inputs = frame,q,sensors,local,h,imputer,reader,snapshot_head,estimators[fold]
        row = score(*inputs)
        if n%97 == 0:
            assert score(*inputs,exhaustive=True) == row
        rows.append(row)
        if len(rows)%500 == 0:
            print('Scored',len(rows),'training frames',flush=True)
    assert [list(r['key']) for r in rows] == split['roster']['rank_fit']
    audit = baseline['out_of_fold_public_value_accuracy']
    assert (sum(r['crossfit_matches'] for r in rows),sum(r['raw_matches'] for r in rows)) == (
        audit['correct_new'],audit['correct_old'])
    atomic_json(root/'rows.json',rows)
    report = compare(rows)
    atomic_json(root/'scores.json',dict(rows=sha(root/'rows.json'),frames=len(rows),
                dialogues=len(split['dialogues']['rank_fit']), **report))
    print('Completed',len(rows),'frames',flush=True)


if __name__ == '__main__':
    main()
