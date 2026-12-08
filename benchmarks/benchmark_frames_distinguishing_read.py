"""One-read comparison of two disagreeing public snapshot fields on the original training fold."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_terminal_donor_gate as donor
from . import edit_closure_frames_fork_roles as language

study, prev, engine = donor.study, donor.prev, donor.engine
ROOT = donor.ROOT / 'distinguishing-read'
FAMILY = donor.FAMILY + 128
MODELS = ('gated_router', 'keep_address', 'force_alternative')


@dataclass
class Contrast:
    alternative: tuple
    incumbent: tuple

    def column(self, report):
        if report == self.alternative:
            return 0
        return 1 if report == self.incumbent else 2


def address_tests(rec, initial, assets, priors):
    frame, _, _, local = study.design.public_record(rec)
    h, _, fitted, _, saved, vocab = assets[:6]
    pub = frame.original[0][0]
    if not pub.links:
        return [dict(q=initial, tests={})]
    rebuilt, _ = prev.snapshot.mem.new_frame(frame, initial, local, fitted, h)
    fresh, masked_history, masked_gold = rebuilt.original[0]
    assert masked_history is masked_gold is None
    k = prev.base.run.partition(pub.key[0])
    fields = defaultdict(set)
    for f, slot in pub.menu:
        if fresh.bank[f].get(slot):
            fields[f].add(slot)
    current, previous = language.words(pub.text), language.words(pub.previous_text)
    lookups = defaultdict(dict)
    for i, link in enumerate(pub.links):
        info = priors[pub.key,i]
        ids, start, p = info['ids'], info['start'], np.asarray(info['p'])
        assert ids == [0,*pub.frames] and info['fold'] == k
        if not start:
            continue
        init = ids.index(start)
        for alt in pub.frames:
            if alt == start:
                continue
            best = ids.index(alt)
            for slot in sorted(fields[alt] & fields[start]):
                a, b = fresh.bank[alt][slot], fresh.bank[start][slot]
                if a == b:
                    continue
                cue = set(link.cues.get(slot, ()))
                cue_a, cue_b = bool(cue.intersection(a)), bool(cue.intersection(b))
                now_a, now_b = language.mentioned(slot,a,current), language.mentioned(slot,b,current)
                old_a, old_b = language.mentioned(slot,a,previous), language.mentioned(slot,b,previous)
                # Both owners are legal. Multiple links can use different tests of the same read.
                for owner in (alt, start):
                    q = (owner,slot)
                    direction = (cue_a if owner==alt else cue_b) or (now_a if owner==alt else now_b)
                    alt_mass = float(p[best])
                    strength = (1+3*(cue_a != cue_b)+2*(now_a != now_b)+(old_a != old_b))
                    relevance = alt_mass * strength * (1+.20*direction) * (1+.10*(owner==alt))
                    extra = (cue_a,cue_b,now_a,now_b,old_a,old_b)
                    entry = (relevance, alt_mass, -alt)
                    old = lookups[q].get(i)
                    if old is None or entry>old[0]:
                        lookups[q][i]=(entry,ids,init,best,p,Contrast(a,b),extra,link.action)
    def score(q):
        return sum(item[0][0] for item in lookups[q].values())
    alternatives = [q for q in lookups if q!=initial]
    choices = [initial]
    if alternatives:
        choices.append(min(alternatives,key=lambda q:(-score(q),q)))
    result=[]
    for q in choices:
        tests={}
        if q in lookups:
            alpha = vocab.get(q[1],{()})
            field = prev.identity.field_values(pub,q,local,saved[k][0],alpha)
            for i,(priority,ids,start,best,p,c,signals,act) in lookups[q].items():
                if c.alternative not in field.values or c.incumbent not in field.values:
                    continue
                pa,pb = (field.background[field.column(v)] for v in (c.alternative,c.incumbent))
                h0 = np.array([pa,pb,max(0.,1-pa-pb)])
                nu = np.bincount([c.column(v) for v in alpha],minlength=3)/len(alpha)
                owner=q[0]
                design=[]
                for j,f in enumerate(ids):
                    role=np.asarray([1.,f==owner,j==best,j==start,f==0,
                                     fresh.bank.get(f,{}).get(q[1])==c.alternative,
                                     fresh.bank.get(f,{}).get(q[1])==c.incumbent],dtype=float)
                    categories=[]
                    for outcome in range(2):
                        same_cue,same_now,same_old=signals[outcome::2]
                        opposite_cue,opposite_now,opposite_old=signals[1-outcome::2]
                        context=[1.,float(owner==ids[best]),same_cue-opposite_cue,same_now-opposite_now,
                                 same_old-opposite_old,act=='switch_frame',act=='request_compare',act=='negate']
                        categories.append(np.outer(role,context).ravel())
                    design.append([categories[0],categories[1],np.zeros_like(categories[0])])
                tests[i]=dict(ids=ids,start=start,best=best,p=p,c=c,x=np.asarray(design),h=h0,nu=nu,
                    signals=signals,priority=priority[0],action=act)
        result.append(dict(q=q,tests=tests))
    return result


def locked_record(rec,q):
    frame,_,_,local=rec
    pub,history,turn=frame.original[0]
    assert q in pub.menu
    owner,= (s for s in history if s['frame_id']==q[0])
    # The same one-cell view is shared by every arm of this intervention.
    one=[dict(frame_id=q[0],info={q[1]:owner['info'][q[1]]})]
    new=replace(frame,original=((pub,one,turn),*frame.original[1:]))
    return new,q,(),local


def posterior(test, coef):
    clean=donor.channel.predict(test['x'],test['h'],coef)
    p=test['p'];start=test['start'];j=test['best']
    joint=p[:,None]*(.75*clean+.25*test['nu'])
    mass=joint.sum(axis=0);post=joint.T/mass[:,None]
    gap=post[:,j]-post[:,start]
    allow=(gap>.25)&(post.argmax(axis=1)==j)&(p[j]-p[start]<=.25)
    ids=test['ids']
    probe=prev.identity.binary.Probe(test['c'],ids,post,np.where(allow,ids[j],ids[start]),np.where(allow,gap,0))
    value=float(mass@np.where(allow,gap,0))
    return probe,value


def features(option, coef):
    options={};gain=0.;best=0.;priority=0.;rare=0.
    for i,test in option['tests'].items():
        probe,utility=posterior(test,coef)
        options[i]=probe
        gain+=utility
        best=max(best,float(probe.delta.max()))
        priority=max(priority,test['priority'])
        rare+=float(test['p'][test['best']])
    return options,dict(gain=gain,peak=best,priority=priority,alt_mass=rare,
                        links=len(options),slot=option['q'][1])


def action_features(left,right):
    return {key+'_'+side:v for side,vals in [('old',left),('new',right)] for key,v in vals.items()}


def run_action(rec, old, option, probes, assets):
    h,reader,fitted,native,saved,vocab,_,state,_=assets
    q=option['q'];k=old['rotation']
    selected=locked_record(rec,q)
    frame=selected[0];alpha=vocab.get(q[1],{()})
    sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    if list(q)==old['q']:
        base=old['counts']
    else:
        base=prev.old.result_for(selected,q,{q:sensors},h,fitted,reader,state,*saved[k][:2],vocab)['counts']['full']
    active={i:b for i,b in probes.items() if np.any(b.delta>.25)}
    counts,diag=engine.run.fit.add_branch(selected,q,active,base,h,fitted,reader,state,sensors,saved[k],alpha) if active else (base,{})
    return dict(q=q,n=len(alpha),original=base,counts=counts,changes=dict(diag))


def score_table(units, matrix, controls):
    return prev.audit.stats.comparisons(units,np.asarray(matrix,dtype=float),
        dict(metrics=['state','copy_source'],controls=controls),FAMILY)


def run(args):
    roster=engine.run.ranking.check_inputs(args)
    code=ROOT/'protocol.json'
    config=dict(code=sha(__file__), predecessor=sha(prev.old.ROOT/'scores.json'), diagnosis=sha(donor.ROOT/'collisions.json'),
        population='All original rank_fit only. No rescoring or selection on old evaluations. All new heads are dialogue-disjoint by role; inherited heads retain their original fit history.',
        proposal='For each historical incumbent consider every other legal historical frame with distinct nonempty public values for the same named slot. Test either owner with one field. Select an alternative using the sum of prior challenger mass weighted by discriminating link cues, current text and previous text. Equal priorities use deterministic IDs. Precompute these two actions without factual data.',
        gate='Fit a three-outcome clean field channel conditional on the referent using the one randomized address per training frame and original 25% replacement distribution. Require challenger to be posterior MAP and cross the original 0.25 source gap. Feed shared evidence to all matched arms, then use the retained closed state decoder.',
        router='For rotation k, fit gate on k+1 and router on k+2. Anchored and alternate arms are randomized uniformly on each eligible training frame and only its assigned historical cell is exposed. Regress signed advantage vs anchor using the difference of the inverse-propensity corrected expected source scores vs same-start locked, retaining all zeros and losses. The public single-read utilities are regression offsets. Ridge penalty 3. Deployment requires predicted net advantage strictly above .30. Force and never-switch conditions are diagnostics.',
        thresholds=prev.read(donor.ROOT/'protocol.json')['thresholds'],family=FAMILY,draws=500000)
    if not code.exists():atomic_json(code,config)
    assert prev.read(code)==config
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    priors={(tuple(r['key']),r['i']):{t:r[t] for t in ('ids','start','p','fold')} for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    original=prev.read(prev.old.ROOT/'rows.json')
    records=list(prev.audit.records(args.inputs))
    assert [list(r[0].original[0][0].key) for r in records]==[r['key'] for r in original]==roster
    menus=[];public=[]
    for rec,r in zip(records,original,strict=True):
        opts=address_tests(rec,tuple(r['q']),assets,priors)
        menus.append(opts)
        public.append(dict(key=r['key'],options=[dict(q=a['q'],tests={i:dict(start=t['ids'][t['start']],
            alt=t['ids'][t['best']],a=t['c'].alternative,b=t['c'].incumbent) for i,t in a['tests'].items()}) for a in opts]))
    atomic_json(ROOT/'public.json',public)
    logs=[];training=defaultdict(list)
    for rec,old,options in zip(records,original,menus,strict=True):
        key=tuple(old['key']);k=old['rotation']
        arm=engine.random_index(key,'frames-two-owner-field-20261207',len(options));a=options[arm]
        (_,past,turn)=locked_record(rec,a['q'])[0].original[0]
        v=prev.base.run.base.prev.native.read_log(past,a['q'])
        gold=prev.base.run.base.prev.native.target(turn,rec[0].original[0][0])[1]
        for i,t in a['tests'].items():
            training[k].append((t['x'],t['h'],t['p'],t['nu'],t['ids'].index(gold[i]),t['c'].column(v),1/len(a['tests'])))
        logs.append(dict(key=key,k=k,j=arm,q=a['q'],v=v))
    coefs={k:donor.channel.train(training[k]) for k in range(3)}
    # For evaluating fold k, gate k+1 scores training rewards in fold k+2.
    # Thus on a logged frame in fold j its reward uses gate j-1.
    for rec,old,options,log in zip(records,original,menus,logs,strict=True):
        if len(options)<2:continue
        j=log['k'];a=options[log['j']]
        probes,_=features(a,coefs[(j-1)%3])
        out=run_action(rec,old,a,probes,assets);n=out['n']
        pts={arm:engine.point(cs,n)[1] for arm,cs in out['counts'].items()}
        reward=pts['candidate']-pts['fixed_plan']
        log.update(reward=str(reward),counts=out['counts'],n=n)
    atomic_json(ROOT/'logged.json',logs)
    print('Locked public menu and one-read training outcomes',flush=True)
    routers={};decisions={}
    for k in range(3):
        train=(k+2)%3;weight=coefs[(k+1)%3];xs=[];ys=[]
        fit_ids=set();test_ids=set()
        for old,options,log in zip(original,menus,logs,strict=True):
            key=tuple(old['key'])
            if old['rotation']==k:test_ids.add(key[0])
            if old['rotation']!=train or len(options)!=2:continue
            fit_ids.add(key[0])
            _,base=features(options[0],weight);_,alt=features(options[1],weight)
            xs.append(action_features(base,alt))
            arm=log['j']
            reward=engine.point(log['counts']['candidate'],log['n'])[1]-engine.point(log['counts']['fixed_plan'],log['n'])[1]
            # Deterministic public forecasts are valid control variates even when inaccurate.
            ys.append(2*(1 if arm else -1)*(float(reward)-(alt if arm else base)['gain']))
        assert fit_ids.isdisjoint(test_ids)
        vec=DictVectorizer();model=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(xs),ys)
        routers[k]=(vec,model)
        for old,options in zip(original,menus,strict=True):
            if old['rotation']!=k:continue
            pred=None
            if len(options)==2:
                _,base=features(options[0],weight);_,alt=features(options[1],weight)
                pred=float(alt['gain']-base['gain']+model.predict(vec.transform([action_features(base,alt)]))[0])
            decisions[tuple(old['key'])]=dict(key=old['key'],chosen=int(pred is not None and pred>.30),advantage=pred)
    with atomic_binary(ROOT/'models.joblib',replace=False) as f:joblib.dump((coefs,routers),f)
    atomic_json(ROOT/'decisions.json',dict(choices=[decisions[tuple(k)] for k in roster],protocol=sha(code),
        model=sha(ROOT/'models.joblib'),public=sha(ROOT/'public.json'),logged=sha(ROOT/'logged.json')))
    print('Frozen address choices before scoring paired arms',flush=True)
    panels=defaultdict(list);units=[];rows=[];diags=defaultdict(Counter)
    for rec,old,options in zip(records,original,menus,strict=True):
        key=tuple(old['key']);c=decisions[key];k=old['rotation']
        outcomes=[]
        for a in options:
            probes,_=features(a,coefs[(k+1)%3])
            outcomes.append(run_action(rec,old,a,probes,assets))
        units.append(dict(key=[(key[0],)],endpoints=old['endpoints']))
        base=[engine.point(old['counts']['candidate'],old['alphabet']),engine.point(outcomes[0]['counts']['candidate'],outcomes[0]['n'])]
        rr=dict(key=key,labels=old['endpoints'],chosen=c['chosen'],options=outcomes)
        rows.append(rr)
        for mode,j in zip(MODELS,(c['chosen'],0,len(outcomes)-1),strict=True):
            out=outcomes[j];n=out['n'];p=[engine.point(out['counts'][a],n) for a in donor.ARMS]
            panels[mode].append([*p,*base,engine.point(out['original']['candidate'],n)])
            diags[mode]['switched']+=j; diags[mode].update(out['changes'])
    atomic_json(ROOT/'rows.json',rows)
    names=[*donor.ARMS[1:],'retained_system','new_gate_at_original','old_gate_at_same_read']
    scores={m:score_table(units,v,names) for m,v in panels.items()}
    atomic_json(ROOT/'scores.json',dict(scores=scores,diagnostic=diags,eligible=sum(len(a)>1 for a in menus),
        channel_training_counts={k:len(v) for k,v in training.items()},rows=sha(ROOT/'rows.json'),
        decisions=sha(ROOT/'decisions.json')))
    print('Completed paired evaluation',len(rows),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for arg in ('inputs','archive','cache','weights'):parser.add_argument('--'+arg,type=Path,required=True)
    run(parser.parse_args())
