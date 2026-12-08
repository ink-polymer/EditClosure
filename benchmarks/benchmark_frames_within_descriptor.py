"""Train and replay the exact-value and collapsed one-read Frames controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_binary,atomic_json,sha
from . import edit_closure_frames_within_descriptor as model
from . import fit_frames_fork_utility as parent

prev,fit,ranking=parent.prev,parent.fit,parent.ranking
ROOT=ranking.ROOT.with_name('edit_closure_frames_within_descriptor_20261207')
FAMILY=parent.FAMILY+256
ARMS=ranking.ARMS


def train(records,receipts,vocab):
    common=defaultdict(list);conditional=defaultdict(list)
    for rec,r in zip(records,receipts,strict=True):
        frame,_,_,_=rec
        pub,past,turn=frame.original[0]
        k=r['fold']
        assert list(pub.key)==r['key'] and k==prev.base.run.partition(pub.key[0])
        if not r['links']:
            continue
        query=fit.model.questions(frame,rec[3])[tuple(r['q'])]
        alpha=vocab.get(query.address[1],{()})
        field=model.design(rec,query,alpha)
        observed=prev.base.run.base.prev.native.read_log(past,query.address)
        b=query.column(observed)
        assert b==r['hit']
        group=np.flatnonzero(field.bit==b)
        ci=field.column(observed); col=list(group).index(ci)
        common[k].append((field.background[group],col,1.))
        truth=prev.base.run.base.prev.native.target(turn,pub)[1]
        for i,l in enumerate(pub.links):
            if l.action in ranking.TARGET:
                x=model.source_features(field,frame,i)[field.ids.index(truth[i])]
                conditional[k].append((x[group],col,1/r['links']))
    return {k:tuple(model.fit_logit([r for j in parts if k!=j for r in parts[j]])
                  for parts in (common,conditional)) for k in range(3)}


def add_diagnostics(diagnostics,value,truth):
    result=Counter()
    for i,inc,p,coarse,full,blind,field in diagnostics:
        if not truth[i]:
            continue
        c=field.column(value); b=field.bit[c]; y=field.ids.index(truth[i])
        actual=np.zeros(len(field.bit));actual[c]=.75
        actual+=.25*field.noise
        result['labels']+=1
        result['factual_unlisted']+=int(c>=len(field.bit)-2)
        result['factual_in_bit_alternatives']+=int((field.bit==b).sum()>1)
        for key,joint in [('full',full),('blind',blind)]:
            post=joint/joint.sum(axis=0)
            result[key+'_loss']-=float(actual@np.log(np.maximum(post[y],1e-300)))
            result[key+'_correct_map']+=int(post[:,c].argmax()==y)
            if inc!=y:
                result['incumbent_wrong'+('_'+key)]+=1
                potential=post[y,c]-post[inc,c]>.25 and post[:,c].argmax()==y and p[y]-p[inc]<=.25
                result[key+'_potential_clean']+=int(potential)
        result['coarse_loss']-=float(actual@np.log(np.maximum(coarse[field.bit,y],1e-300)))
    return dict(result)


def score_at(rec,q,parts,old_counts,coarse_gold,h,trained,reader,state,native,saved,vocab,ref,binary,weights):
    frame,_,_,_=rec
    pub,past,turn=frame.original[0]
    alpha=vocab.get(q[1],{()})
    sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    if old_counts is None:
        old_counts=prev.old.result_for(rec,q,{q:sensors},h,trained,reader,state,*saved[:2],vocab)['counts']['full']
    spec=parts.get(q)
    full,blind,values,diag=model.options(rec,spec,ref,binary,weights,alpha)
    bit,_=fit.options(rec,spec,ref,binary,alpha)
    result={};counts={}
    for name,opts in [('full',full),('blind',blind),('bit',bit)]:
        if opts:
            result[name],counts[name]=fit.add_branch(rec,q,opts,old_counts,h,trained,reader,state,sensors,saved,alpha)
        else:
            result[name]={a:old_counts[a] for a in ARMS};counts[name]={}
    if coarse_gold is not None:
        assert all(result['bit'][a]==coarse_gold[a] for a in ARMS)
    assert all(v['fixed_plan']==old_counts['fixed_plan'] for v in result.values())
    observed=prev.base.run.base.prev.native.read_log(past,q)
    gold=prev.base.run.base.prev.native.target(turn,pub)[1]
    return dict(q=q,n=len(alpha),arms=result['full'],blind=result['blind']['candidate'],bit=result['bit']['candidate'],
                legacy=old_counts['candidate'],diag=counts,calibration=add_diagnostics(diag,observed,gold),
                expected_full=values[0],expected_blind=values[1])


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('stage',choices=['fit','menu','score'])
    args=cli.parse_args()
    roster=ranking.check_inputs(args)
    previous=prev.read(prev.old.ROOT/'rows.json')
    receipts=prev.read(fit.ROOT/'training.json')
    stats=prev.read(fit.ROOT/'scores.json')
    assert stats['training']==sha(fit.ROOT/'training.json') and stats['model']==sha(fit.ROOT/'heads.joblib')
    bitmenu=parent.experiment.menu.ROOT/'rows.json'
    assert sha(bitmenu)==prev.read(parent.experiment.menu.ROOT/'scores.json')['rows']
    protocol=dict(model=sha(model.__file__),runner=sha(__file__),bit_training=stats['training'],binary_model=stats['model'],
        fork_prior=sha(ranking.ROOT/'public-priors.json'),initial_menu=sha(bitmenu),
        roster='Original rank_fit; all extra heads evaluated on separate dialogue rotations. Older shared components retain their original fitting history. No old test inputs scored.',
        method='Train a within-descriptor value distribution using the exact same one-address training receipts as the binary witness. A common background predicts the concrete report conditional on the descriptor bit. A learned source/value association combines public fork histories and candidate-specific values. Balance the source and response marginals separately inside each clean descriptor bin. Mix once with 25% uniform replacement. Pooling the noisy rows exactly reconstructs the frozen binary source model. Blind-value control keeps the same response marginal and permits pure corruption inference while removing extra clean source association.',
        addresses='Before seeing any responses commit the original address, previous binary choice, and maximum predicted source utility among other descriptor addresses for the full-value model. Ties favor public descriptor priority. Deduplicate actions. Each intervention and matched control receives one answer. Freeze scores before reward learning. Additional decoder and selector comparisons are exploratory on rank_fit.',
        threshold=prev.read(fit.ROOT/'protocol.json')['thresholds'],family=FAMILY,draws=500000,
        router='Within each outer gate fold train on one dialogue half and validate on the other. Log one randomized action per training frame from the distinct original and nominated addresses. Train on the expected final source success minus the same-address locked score. Report all three controls, a same-address binary comparator, and the previous full candidate. Preserve .30 strictly for any move and guard the .25 evidence crossing.')
    records=list(prev.audit.records(args.inputs))
    assert [list(r[0].original[0][0].key) for r in records]==roster==[r['key'] for r in previous]
    h,_,reader,_,trained=prev.audit.training.inputs(args)
    vocab={s:set(v) for s,v in h[0][-1].items()}
    if args.stage=='fit':
        atomic_json(ROOT/'protocol.json',protocol)
        w=train(records,receipts,vocab)
        with atomic_binary(ROOT/'heads.joblib',replace=False) as f:joblib.dump(w,f)
        atomic_json(ROOT/'freeze.json',dict(model=sha(ROOT/'heads.joblib'),protocol=sha(ROOT/'protocol.json')))
        return
    assert prev.read(ROOT/'protocol.json')==protocol
    assert prev.read(ROOT/'freeze.json')['model']==sha(ROOT/'heads.joblib')
    w=joblib.load(ROOT/'heads.joblib');binary=joblib.load(fit.ROOT/'heads.joblib')
    ref={(tuple(r['key']),r['i']):{k:r[k] for k in ('p','start')} for r in prev.read(ranking.ROOT/'public-priors.json')}
    old=prev.read(bitmenu)
    if args.stage=='menu':
        choices=[]
        for rec,r,orig in zip(records,old,previous,strict=True):
            frame=rec[0];pub=frame.original[0][0];k=orig['rotation']
            anchor=tuple(r['anchor']);assert anchor==tuple(orig['q'])
            pool=fit.model.questions(frame,rec[3]);values={}
            for q,s in pool.items():
                alpha=vocab.get(q[1],{()})
                values[q]=model.options(rec,s,ref,binary[k],w[k],alpha)[2]
            alternative=max((q for q in pool if q!=anchor),key=lambda q:(values[q][0],pool[q].priority),default=None)
            coarse=tuple(r['alternative']) if r['alternative'] else None
            menu=list(dict.fromkeys([q for q in (anchor,coarse,alternative) if q is not None]))
            choices.append(dict(key=pub.key,k=k,anchor=anchor,binary=coarse,full=alternative,pool=len(pool),
                actions=[dict(q=q,expected=values.get(q,(0.,0.)),kind=pool[q].cue if q in pool else 'none',
                              priority=pool[q].priority if q in pool else 0.) for q in menu]))
        atomic_json(ROOT/'menus.json',choices)
        atomic_json(ROOT/'menu-lock.json',dict(menus=sha(ROOT/'menus.json'),freeze=sha(ROOT/'freeze.json')))
        return
    assert prev.read(ROOT/'menu-lock.json')['menus']==sha(ROOT/'menus.json')
    choices=prev.read(ROOT/'menus.json')
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    saved=joblib.load(prev.old.ROOT/'models.joblib')
    prior_bit=prev.read(parent.experiment.ROOT/'rows.json')
    bit_anchor=prev.read(fit.ROOT/'rows.json')
    result=[]
    for rec,r,s,b,z in zip(records,previous,choices,prior_bit,bit_anchor,strict=True):
        pub=rec[0].original[0][0]
        assert list(pub.key)==r['key']==s['key']==b['key']==z['key']
        k=r['rotation'];anchor=tuple(r['q'])
        pool=fit.model.questions(rec[0],rec[3]);actions=[]
        for action in s['actions']:
            q=tuple(action['q'])
            base=r['counts'] if q==anchor else None
            oldbit=z['counts'] if q==anchor else b['counts'] if list(q)==b['q'] else None
            a=score_at(rec,q,pool,base,oldbit,h,trained,reader,state,native,saved[k],vocab,ref,binary[k],w[k])
            np.testing.assert_allclose([a['expected_full'],a['expected_blind']],action['expected'])
            actions.append(a)
        result.append(dict(key=pub.key,labels=r['endpoints'],actions=actions))
        if len(result)%1000==0:print('Scored',len(result),'frames',flush=True)
    atomic_json(ROOT/'interventions.json',result)
    atomic_json(ROOT/'scores-lock.json',dict(interventions=sha(ROOT/'interventions.json'),menus=sha(ROOT/'menus.json')))


if __name__=='__main__':
    main()
