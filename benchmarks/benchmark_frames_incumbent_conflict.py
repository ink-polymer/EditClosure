"""Cross-fit a one-read incumbent contradiction against an already supported alternative."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np

from experiments.io import atomic_json, atomic_binary, sha
from . import benchmark_frames_grounded_request as run
from . import edit_closure_frames_incumbent_conflict as model
from . import edit_closure_frames_shared_admission as shared_gate
from . import diagnose_frames_pair_scope as scope

base, trial = run.base, run.trial
ROOT = scope.ROOT.parent / 'typed-incumbent-conflict'
FAMILY = scope.FAMILY + 256
ARMS = [*base.run.ARMS, 'native', 'native_independent', 'native_trippy', 'previous_policy']


def frozen(name, value):
    path = ROOT / name
    if not path.exists(): atomic_json(path, value)
    return trial.read(path)


def save_models(name, obj):
    with atomic_binary(ROOT/name, replace=False) as stream:
        joblib.dump(obj, stream, compress=3)


def native_options(rec, row, arm, test, h, shared, heads):
    q = tuple(arm['q'])
    o = trial.execute(rec,row,base.p.option(q),{},h,shared,heads)
    counts = {n:np.array(o['counts'][n],dtype=int) for n in base.run.ARMS}
    for new, n in [('native','candidate'),('native_independent','rules_on_independent'),('native_trippy','trippy_mpnet')]:
        counts[new] = counts[n].copy()
    flags = Counter()
    info = None
    if test:
        t, probe = test; i = t.i
        actual, gold = base.p.old.single_cell(rec,q)
        pos = t.witness.column(actual)
        flags.update(nominated=1, right=int(t.target==gold[1][i]), factual_conflict=int(pos==2),
            right_and_conflict=int(pos==2 and t.target==gold[1][i]), licensed=int(probe.delta[2]>.25))
        info = dict(i=i, target=t.target, incumbent=t.incumbent, post=arm['margin'],
                    before=arm['before'], support=arm['support'], conflict=pos==2, truth=int(gold[1][i]))
        if probe.delta[2]>.25:
            alpha = shared[1][5].get(q[1], {()})
            decode = base.p.job.verifier.direct_decoder(rec,q,shared[1])
            table = base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
            _, old, _, _ = base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
            for v in sorted(alpha | {actual}):
                if t.witness.column(v)!=2 or (i in old and old[i].delta[old[i].field.column(v)]>.25):
                    continue
                before = decode(v,old); proposed = decode(v,{**old,i:probe})
                revised = shared_gate.revise(before,proposed,i,t.incumbent,t.target)
                if revised is before:
                    continue
                flags['accepted_returns']+=1
                for n in base.run.ARMS:
                    def hits(plan): return np.asarray(base.run.prev.audit.count(plan,q,v,gold)[0])
                    change = hits(revised[n]) - hits(before[n])
                    counts[n] += np.outer([v==actual,v in alpha],change)
                    if n=='candidate' and v==actual:
                        flags.update(clean_repairs=int(change[1]>0),clean_errors=int(change[1]<0))
    return dict(q=list(q), n=o['n'], start=o['start'], counts={k:v.tolist() for k,v in counts.items()},
                flags=dict(flags), nomination=info)


def main(args):
    p,shared = base.prep.load(args)
    records = list(base.run.records_for_fit(args))
    group_ids = [{r['key'][0] for r in p if r['rotation']==k} for k in range(3)]
    assert len(set.union(*group_ids)) == sum(map(len,group_ids)) == 626
    archive = trial.read(run.ROOT/'scores.json'); assert archive['rows']==sha(run.ROOT/'rows.json')
    prev_rows = trial.read(run.ROOT/'rows.json')
    preread = joblib.load(run.ROOT/'request-heads.joblib')
    menus=[]; xs=[]
    for rec, row, other in zip(records,p,prev_rows,strict=True):
        mask=base.run.study.design.public_record(rec); pub=mask[0].original[0][0]
        assert list(pub.key)==row['key']==other['key']
        menus.append(model.build(mask,shared[0]))
        xs.append(run.model.utterance_rows(pub,mask[3][0],shared[0]) if menus[-1] else [])
    protocol=dict(code=sha(__file__),model=sha(model.__file__), parent=sha(run.ROOT/'scores.json'),
        prior_model=sha(run.ROOT/'request-heads.joblib'), scope=sha(scope.ROOT/'ceilings.json'),
        data=sha(args.inputs), family=FAMILY, rotations='One of three dialogue groups for likelihood/rank, another for routing, third for scoring.',
        design='Read incumbent slot to test a positive typed or literal request. Only a comparable, fully observed nonmatching '
        'return challenges its source. Abstain on placeholders, unparsed numeric/date reports and ambiguous text predicates. Competitors must '
        'already match in the public shadow. Estimate how predictive a contradiction actually is, '
        'including wrong-source and no-gain training examples; require positive likelihood contrast, a '
        'posterior MAP gap over .25 and all original pre-read gates. Preserve original native updates and '
        'apply final veto identically to independent and TripPy. Frozen MPNet, state .02, route .30, '
        'one paid address per arm, 25% uniform replacement, rank_fit only.')
    assert frozen('protocol.json',protocol)==protocol
    if not (ROOT/'heads.joblib').exists():
        heads,ranks,allocation,logs=run.prev.heads_for(records,menus,p,shared)
        frozen('allocation.json',allocation);frozen('source-fit.json',logs)
        save_models('heads.joblib',(heads,ranks))
    heads,ranks=joblib.load(ROOT/'heads.joblib')
    actions_fit=[]; actions_eval=[]; schedule=[]
    for rec,m,x,row,old in zip(records,menus,xs,p,prev_rows,strict=True):
        key=tuple(row['key']);pub=rec[0].original[0][0];q=tuple(old['options'][old['chosen']]['q'])
        k=row['rotation'];arms=[]
        for h,col in (((k-1)%3,actions_fit),((k+1)%3,actions_eval)):
            if m:
                pair=trial.pair_priors(rec,h,shared)
                vec,w=preread[h]
                ranked=run.prev.rank_menu(m,shared[0],key,ranks[h])
                act,a=run.choices(ranked,q,pub,shared,[vec.transform(z)@w for z in x],pair,heads[h])
            else:
                act={q:(base.p.option(q),None)};a=[act[q][0]]
            col.append(act);arms.append(a)
        schedule.append(dict(key=row['key'],rotation=k,fit=arms[0],eval=arms[1],
            j=base.run.engine.random_index(key,trial.ROUTE_SALT,len(arms[0]))))
    stored=frozen('schedule.json',schedule)
    for new,locked in zip(schedule,stored,strict=True):
        assert new['key']==locked['key'] and new['j']==locked['j'] and new['rotation']==locked['rotation']
        for side in ('fit','eval'):
            for a,b in zip(new[side],locked[side],strict=True):
                assert a.keys()==b.keys()
                for k,v in a.items():
                    if k=='q': assert list(v)==b[k]
                    elif isinstance(v,float):
                        assert abs(v-b[k])<1e-11 and (k!='peak' or (v>.25)==(b[k]>.25))
                    else: assert v==b[k]
    if not (ROOT/'choices.json').exists():
        routes,rew,picks=run.train_router(records,p,actions_fit,stored,shared,heads)
        frozen('rewards.json',rew);save_models('routers.joblib',routes)
        frozen('choices.json',dict(rows=picks,receipts={n:sha(ROOT/n) for n in
            ('protocol.json','allocation.json','source-fit.json','heads.joblib','schedule.json','rewards.json','routers.joblib')}))
    locked=trial.read(ROOT/'choices.json')
    assert all(sha(ROOT/n)==v for n,v in locked['receipts'].items())
    print('Frozen',sum(len(s['eval'])>1 for s in stored),'alternatives,',sum(r['chosen'] for r in locked['rows']),'switches',flush=True)
    if not (ROOT/'rows.json').exists():
        data=[]
        for rec,row,opts,acts,pick in zip(records,p,stored,actions_eval,locked['rows'],strict=True):
            assert row['key']==opts['key']==pick['key']
            h=(row['rotation']+1)%3
            outputs=[native_options(rec,row,arm,acts[tuple(arm['q'])][1],h,shared,heads) for arm in opts['eval']]
            data.append(dict(key=row['key'],labels=row['endpoints'],chosen=pick['chosen'],options=outputs))
        frozen('rows.json',data)
    rows=trial.read(ROOT/'rows.json');prevs={tuple(r['key']):r['options'][r['chosen']] for r in prev_rows}
    panels={}; flags={}
    for n,choose in [('primary',lambda r:r['chosen']),('forced',lambda r:-1),('original',lambda r:0)]:
        def point(r,arm):
            if arm=='previous_policy':return run.prev.past.paired.point(prevs[tuple(r['key'])],'candidate')
            return run.prev.past.paired.point(r['options'][choose(r)],arm)
        panels[n]=run.prev.past.paired.paired(rows,ARMS,point,FAMILY)
        counters=Counter()
        for r in rows: counters.update(r['options'][choose(r)]['flags'])
        flags[n]=dict(counters)
    result=dict(panels=panels,flags=flags,family=FAMILY,choices=sha(ROOT/'choices.json'),rows=sha(ROOT/'rows.json'))
    assert frozen('scores.json',result)==result
    print(flags,flush=True)


if __name__=='__main__':
    main(base.prep.prev.prev.parser().parse_args())
