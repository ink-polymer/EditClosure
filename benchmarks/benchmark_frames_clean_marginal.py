"""Cross-fitted return-law calibration and branch-specific net-correction routing on Frames."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import edit_closure_frames_clean_marginal as model
from . import fit_frames_reachable_origin_route as last
from . import benchmark_frames_reference_language as decoder
from . import verify_frames_distinguishing_read as verifier


run = last.run
ROOT = run.ROOT/'calibrated-clean-law'
FAMILY = last.FAMILY + 128
MODES = ('calibrated','imputer','writer')
BRANCHES = ('clean','noise')
PARENT = run.ROOT


def locked_inputs(args):
    roster, priors, assets, parents = run.inputs(args)
    lock = run.prev.read(PARENT/'choices.json')
    for name, file in [('head','heads.joblib'),('training','training.json'),('schedule','schedule.json')]:
        assert lock[name] == sha(PARENT/file)
    schedule = run.prev.read(PARENT/'schedule.json')
    logs = run.prev.read(PARENT/'training.json')
    groups = [set() for _ in range(3)]
    for key, row, s, log in zip(roster, parents, schedule, logs, strict=True):
        assert key == row['key'] == s['key'] == log['key']
        assert log['address'] == s['options'][s['j']] and row['rotation'] == s['rotation']
        assert s['j'] == run.engine.random_index(tuple(key),run.SALT,len(s['options']))
        groups[s['rotation']].add(key[0])
    assert len(set.union(*groups)) == sum(map(len,groups))
    gates,_ = joblib.load(PARENT/'heads.joblib')
    return priors, assets, parents, schedule, logs, gates


def public(rec):
    frame,_,_,local = run.study.design.public_record(rec)
    pub,h,y = frame.original[0]
    assert h is y is None
    return pub, local, run.model.Ledger(pub, local)


def designs(rec, row, schedule, assets, priors):
    opts = run.model.options(rec,tuple(row['q']),assets,priors)
    assert [list(o['q']) for o in opts] == schedule['options']
    pub, local, ledger = public(rec)
    return opts, [model.report_design(pub,local,o,assets,ledger) for o in opts]


def features(arms, branch):
    keys = ('slot','links','peak',branch+'_gain',branch+'_licenses')
    return run.route.action_features(*[{k:a[k] for k in keys} for a in arms])


def freeze(args):
    priors,assets,parents,schedule,logs,gates = locked_inputs(args)
    protocol = dict(scope='Original rank_fit dialogue folds only. Prior upstream fitting history unchanged.',
        receipts={k:sha(PARENT/k) for k in ('choices.json','schedule.json','heads.joblib','training.json','scores.json')},
        code=sha(__file__),model=sha(model.__file__),input=sha(args.inputs),family=FAMILY,
        method='Fit the factual report marginal at precisely the one previously randomized purchased address per frame. '
        'Multinomial log likelihood with a frozen imputer offset and public witness, owner and local context features, '
        'L2 coefficient 2. Hold the association odds of the trained writer likelihood fixed, preserve the source '
        'prior and enforce the calibrated clean report law. Add independent 25% uniform replacement afterward.',
        router='Same two pre-read addresses and same prospectively logged allocation as the parent snapshot study. '
        'Fit separate reward residuals for factual and uniformly replaced branches. Each uses the number of correct '
        'sources of the complete system centered on the common start. Fit on rotation k+2, with the source and marginal '
        'heads fitted on k+1; evaluate on k. Known randomization probability .5 on paired actions. '
        'Combine branch estimates with fixed .75/.25 weights. Primary is the calibrated law; controls at same '
        'address include the unprojected writer channel and projection onto the unmodified imputer marginal.',
        thresholds='Frozen MPNet; one address per frame; source crosses .25, state .02, address expected gain >.30. '
                   '500000 dialogue-paired draws; original extreme-tail guards. Forced alternative diagnostic only.')
    atomic_json(ROOT/'protocol.json',protocol)
    records = list(run.records_for_fit(args))
    fitting = defaultdict(list)
    for rec,s,log in zip(records,schedule,logs,strict=True):
        pub,local,ledger = public(rec)
        assert list(pub.key) == s['key']
        q = tuple(log['address'])
        assert q in pub.menu
        f,x,offset = model.report_design(pub,local,dict(q=q,tests={}),assets,ledger)
        fitting[s['rotation']].append((x,offset,f.column(tuple(log['factual']))))
    heads = {k:model.fit_marginal(fitting[k]) for k in range(3)}
    training = defaultdict(list)
    forecast_rows, reward_log = [], []
    for rec,row,s,log in zip(records,parents,schedule,logs,strict=True):
        k,j = s['rotation'],s['j']
        opts,d = designs(rec,row,s,assets,priors)
        eval_head = (k+1)%3
        forecasts = [model.propose(o,gates[eval_head],v,heads[eval_head],'calibrated')[1]
                     for o,v in zip(opts,d,strict=True)]
        forecast_rows.append(forecasts)
        if len(opts) == 1:
            continue
        head = (k-1)%3
        observed = [model.propose(o,gates[head],v,heads[head],'calibrated')[:2]
                    for o,v in zip(opts,d,strict=True)]
        arm = opts[j]
        pub,one,turn = run.route.locked_record(rec,arm['q'])[0].original[0]
        assert len(one)==1 and one[0]['frame_id']==arm['q'][0] and set(one[0]['info'])=={arm['q'][1]}
        native = run.prev.base.run.base.prev.native
        assert native.read_log(one,arm['q']) == tuple(log['factual'])
        truth = native.target(turn,pub)[1]
        center = sum(bool(y) and y==priors[pub.key,i]['start'] for i,y in enumerate(truth))
        assert center == log['center']
        out = run.route.run_action(rec,row,arm,observed[j][0],assets)
        counts = out['counts']['candidate']
        rewards = [counts[0][1]-center,Fraction(counts[1][1],out['n'])-center]
        assert (3*rewards[0]+rewards[1])/4 == run.engine.point(counts,out['n'])[1]-center
        arm_stats = [a for _,a in observed]
        for branch,value in zip(BRANCHES,rewards,strict=True):
            residual = (2 if j else -2)*(float(value)-arm_stats[j][branch+'_gain'])
            training[k,branch].append((features(arm_stats,branch),residual))
        reward_log.append(dict(key=row['key'],j=j,q=arm['q'],head=head,n=out['n'],counts=counts,
                               center=center,rewards=list(map(str,rewards))))
    routers = {}
    for k in range(3):
        for branch in BRANCHES:
            x,y = zip(*training[(k+2)%3,branch],strict=True)
            vec = DictVectorizer()
            reg = Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
            routers[k,branch] = (vec,reg)
    choices = []
    for row,arms in zip(parents,forecast_rows,strict=True):
        pred = []
        if len(arms)==2:
            for branch in BRANCHES:
                vec,reg = routers[row['rotation'],branch]
                residual = reg.predict(vec.transform([features(arms,branch)]))[0]
                pred.append(float(arms[1][branch+'_gain']-arms[0][branch+'_gain']+residual))
        gain = .75*pred[0]+.25*pred[1] if pred else None
        choices.append(dict(key=row['key'],branch_gains=pred,gain=gain,chosen=int(gain is not None and gain>.30)))
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:
        joblib.dump((heads,routers),f,compress=3)
    atomic_json(ROOT/'training.json',reward_log)
    atomic_json(ROOT/'choices.json',dict(choices=choices,heads=sha(ROOT/'heads.joblib'),
                training=sha(ROOT/'training.json'),protocol=sha(ROOT/'protocol.json')))
    print('Froze marginal, address and source policies.',flush=True)


def check_branch_replay(rec, q, assets, probes, actual, truth, counts, base):
    """Independently replay the factual read plus every changed uniform-replacement value."""
    alphabet = assets[5].get(q[1],{()})
    relevant = [v for v in alphabet | {actual} if any(b.delta[b.field.column(v)]>.25 for b in probes.values())]
    deltas = {a:np.zeros((2,2),int) for a in run.ARMS}
    if relevant:
        decode = verifier.direct_decoder(rec,q,assets)
        for value in relevant:
            initial,final = decode(value,{}),decode(value,probes)
            for a in run.ARMS:
                before = run.prev.audit.count(initial[a],q,value,truth)[0]
                after = run.prev.audit.count(final[a],q,value,truth)[0]
                change = np.subtract(after,before)
                if value==actual:
                    deltas[a][0] += change
                if value in alphabet:
                    deltas[a][1] += change
    for a in run.ARMS:
        np.testing.assert_array_equal(np.array(base[a])+deltas[a],counts[a])
    return len(relevant)


def score(args):
    priors,assets,parents,schedule,logs,gates = locked_inputs(args)
    locked = run.prev.read(ROOT/'choices.json')
    assert all(sha(ROOT/f)==locked[k] for k,f in [('heads','heads.joblib'),('training','training.json'),
                                                 ('protocol','protocol.json')])
    protocol = run.prev.read(ROOT/'protocol.json')
    assert protocol['code']==sha(__file__) and protocol['model']==sha(model.__file__)
    heads,_ = joblib.load(ROOT/'heads.joblib')
    old = run.prev.read(PARENT/'rows.json')
    assert sha(PARENT/'rows.json') == run.prev.read(PARENT/'scores.json')['rows']
    rows, proper, units = [], [], []
    matrices = {'primary':[], 'forced_alternative':[]}
    diagnostics = Counter()
    errors = {tuple(r['key']):r['details'] for r in run.prev.read(run.prev.ROOT/'source-opportunities/observations.json')}
    events = []
    for rec,row,s,log,orig,c in zip(run.records_for_fit(args),parents,schedule,logs,old,locked['choices'],strict=True):
        assert row['key']==orig['key']==c['key']
        opts,d = designs(rec,row,s,assets,priors)
        k = (row['rotation']+1)%3
        outcomes = []
        for j,(opt,design,base) in enumerate(zip(opts,d,orig['options'],strict=True)):
            q = opt['q']
            pub,one,turn = run.route.locked_record(rec,q)[0].original[0]
            assert len(one)==1 and set(one[0]['info'])=={q[1]} and one[0]['frame_id']==q[0]
            native = run.prev.base.run.base.prev.native
            actual = native.read_log(one,q)
            truth = native.target(turn,pub)
            field,x,offset = design
            iy = field.column(actual)
            scores,all_laws = {},{}
            for mode in MODES:
                probes,forecast,laws = model.propose(opt,gates[k],design,heads[k],mode)
                counts,_ = decoder.score_at(rec,opt,probes,base,assets)
                if mode=='writer':
                    assert counts==base['counts']
                if mode=='calibrated':
                    diagnostics['verified_addresses'] += 1
                    diagnostics['direct_response_replays'] += check_branch_replay(
                        rec,q,assets,probes,actual,truth,counts,base['original'])
                scores[mode] = counts
                all_laws[mode] = laws
                if mode=='imputer':
                    continue
                for i,b in probes.items():
                    if b.delta[iy]>.25:
                        inc = priors[pub.key,i]['start']
                        y = truth[1][i]
                        events.append(dict(key=row['key'],j=j,i=i,mode=mode,chosen=j==c['chosen'],
                            forced=j==len(opts)-1,gold=y,pred=int(b.predicted[iy]),inc=inc))
                for z in errors.get(pub.key,()):
                    if z['right_methods']:
                        continue
                    i,y=z['position'],z['source']
                    b=probes.get(i)
                    if b is not None and b.delta[iy]>.25 and b.predicted[iy]==y:
                        diagnostics[mode+'_factual_common_error_at_an_address'] += 1
            if j==s['j']:
                assert list(q)==log['address'] and tuple(log['factual'])==actual
                base_h = softmax(offset)
                prediction = softmax(offset+x@heads[k])
                def nll(prob):
                    return float(-np.log(max(prob[iy],1e-300)))
                proper.append(dict(key=row['key'],fold=row['rotation'],references=len(opt['tests']),
                    imputer=nll(base_h),calibrated=nll(prediction),
                    writer=np.mean([nll(l) for l in all_laws['writer'].values()]).item() if opt['tests'] else None,
                    factual_named=bool(field.values[iy]),base_top1=int(iy==base_h.argmax()),
                    calibrated_top1=int(iy==prediction.argmax())))
            outcomes.append(dict(q=q,n=base['n'],scores=scores))
        rows.append(dict(key=row['key'],labels=row['endpoints'],chosen=c['chosen'],options=outcomes))
        units.append(dict(key=[(row['key'][0],)],endpoints=row['endpoints']))
        for panel,j in [('primary',c['chosen']),('forced_alternative',len(opts)-1)]:
            o=outcomes[j]; n=o['n']
            matrices[panel].append([*[run.engine.point(o['scores']['calibrated'][a],n) for a in run.ARMS],
                        *[run.engine.point(o['scores'][mode]['candidate'],n) for mode in ('writer','imputer')],
                        run.engine.point(row['counts']['candidate'],row['alphabet'])])
    assert len(proper)==len(rows)
    controls=[*run.ARMS[1:],'same_address_writer','same_address_imputer','retained_system']
    def pair(rows):
        return run.prev.audit.stats.comparisons(units,np.array(rows,dtype=float),
                dict(metrics=['state','copy_source'],controls=controls),FAMILY)
    atomic_json(ROOT/'rows.json',rows)
    atomic_json(ROOT/'return-probabilities.json',proper)
    atomic_json(ROOT/'factual-licenses.json',events)
    atomic_json(ROOT/'scores.json',dict(panels={p:pair(m) for p,m in matrices.items()},checks=dict(diagnostics),
                choices=sha(ROOT/'choices.json'),rows=sha(ROOT/'rows.json'),proper=sha(ROOT/'return-probabilities.json'),
                events=sha(ROOT/'factual-licenses.json')))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=('all','freeze','score'),default='all')
    args=parser.parse_args()
    if args.phase in ('all','freeze'):
        freeze(args)
    if args.phase in ('all','score'):
        score(args)
