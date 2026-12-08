"""Development-only paired experiment for previously ungrounded references."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_joint_read as base
from . import edit_closure_frames_discourse as discourse


UPSTREAM=base.prev.prior.data.RESULTS/'edit_closure_frames_joint_read_20261206'
FAMILY=base.FAMILY+72


def prepare(cases,corpus,heads):
    for case in cases:
        pub=case[0]
        prep=base.engine.before(pub,heads[0],heads[1],heads[3],heads[5],include_disputed=True)
        context=discourse.history(corpus[pub.key[0]]['turns'],pub) if any(not l.cues for l in pub.links) else None
        yield case,prep,context


def candidates(item,ranker,mode):
    case,prepared,history=item
    return [] if history is None else discourse.nominate(case[0],prepared,history,ranker,mode)


def data_for_gate(items,ranker,mode,heads):
    samples=[]
    for item in items:
        (pub,past,turn),_,_=item
        _,truth=base.prev.native.target(turn,pub)
        for w in candidates(item,ranker,mode):
            y=truth[w.link]
            if not y:
                continue
            actual=base.prev.native.read_log(past,(w.frame,w.slot))
            alphabet=heads[0][-1].get(w.slot,(base.prev.native.EMPTY,))
            mass=.75*(w.token in actual)+.25*sum(w.token in v for v in alphabet)/len(alphabet)
            label=0 if y==w.frame else 1 if y==w.old else 2
            samples.append((w,label,mass))
    return samples


def plans(items,heads,lock,ranker,calibration,mode):
    for item in items:
        case,prep,_=item
        witnesses=candidates(item,ranker,mode)
        q,prepared,active=discourse.plan(case[0],prep,heads[4],lock['read_floor'],witnesses,calibration)
        yield case,q,prepared,active,witnesses


def refit_trippy(items,heads):
    a,state,_,_,_,_=heads
    original,vocab=a[3:]
    x,y=[],[]
    models=base.engine.models
    z=original.pca.transform([case[0].embedding for case,*_ in items])
    for ((pub,past,turn),q,prep,*_),embedding in zip(items,z,strict=True):
        response=base.prev.native.read_log(past,q)
        pool=models.prior_options(pub,vocab)
        pool,scores,*_=base.engine.decode.table(pub,pool,q,response,state,original,a[2])
        locked=prep[2][True][0]
        gold,_=base.prev.native.target(turn,pub)
        rows=models.gate_rows(pub,locked,pool,{f'mpnet_{i}':v for i,v in enumerate(embedding)},scores)
        for (s,opts),row in zip(pool.items(),rows,strict=True):
            value=gold.get(s,base.prev.native.EMPTY)
            allowed={o.mode for o in opts if o.value==value}
            if models.materialize(s,locked.get(s,base.engine.decode.EMPTY),q,response).value==value:
                allowed.add('keep')
            if allowed:
                x.append(row)
                y.append(next(k for k in base.prev.native.MODES if k in allowed))
    assert set(y)==set(base.prev.native.MODES)
    gate=models.logit_fit(x,y,c=8.,balance='balanced')
    return (*a[:3],replace(original,gate=gate),vocab)


def contrast(rows,before):
    scorer=base.prev.prior.scorer
    assert [(r['key'],r['copy_labels']) for r in rows]==[(r['key'],r['copy_labels']) for r in before]
    values=np.stack((scorer.points(rows)[:,0],scorer.points(before)[:,0]),axis=1)
    clusters=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
    return scorer.stats.comparisons(clusters,values,{'metrics':['state','copy_source'],'controls':['joint_read']},FAMILY)


def replay(items,heads,lock,ranker,cal,mode,matched,old_rows,keys):
    old=heads[4]
    routed=discourse.RoutedModel(old)
    probe=replace(old,model=routed,vectorizer=routed,report_gate=routed)
    h=(matched,*heads[1:4],probe,heads[5])
    rows=[]
    audit=Counter()
    for ((pub,past,turn),q,prepared,active,witnesses),before in zip(
            plans(items,heads,lock,ranker,cal,mode),old_rows,strict=True):
        assert before['key']==pub.key and q in pub.menu
        row=base.engine.tally(pub,past,turn,*h,lock['read_floor'],(.25,),address=q,prepared=prepared)[.25]
        rows.append(row)
        audit['activated']+=int(active)
        audit['changed_address']+=q!=before['address']
        audit['with_public_nomination']+=bool(witnesses)
        if not active:
            assert q==before['address']
            assert all(row['outcomes'][k]==before['outcomes'][k] for k in row['outcomes'] if k!='trippy_mpnet')
        audit['changed_scored_frame']+=row['outcomes']['candidate']!=before['outcomes']['candidate']
    stats=base.prev.prior.scorer.score(rows,{'roster':{'test':keys},'family':FAMILY,'bootstrap_draws':500000})
    stats.pop('factorial_prediction_change_frames')
    stats.update(audit=dict(audit),against_joint_read=contrast(rows,old_rows))
    return rows,stats


def main():
    p=ArgumentParser(description=__doc__)
    for name in ('archive','weights','cache','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    corpus,z,split,_=base.prev.inputs(args)
    heads,lock=base.load(UPSTREAM)
    assert (lock['source_gate'],lock['state_gate'],lock['read_floor'])==(.25,.02,.30)
    groups={}
    for fold in ('rank_fit','gate_fit','select'):
        groups[fold]=list(prepare(base.prev.confidence.run_cases(corpus,z,split['roster'][fold],heads[0]),corpus,heads))
    samples=[]
    for (pub,_,turn),prepared,history in groups['rank_fit']:
        _,truth=base.prev.native.target(turn,pub)
        for i,link in enumerate(pub.links):
            if not link.cues:
                samples.append((discourse.frame_features(pub,prepared,i,history),prepared[1][2].index(truth[i])))
    ranker=discourse.fit_ranker(samples)
    audit={'rank_fit_references':len(samples),'split_sha':sha(base.prev.prior.lineage.PREVIOUS/'split.json'),
           'base_freeze':sha(UPSTREAM/'freeze.json'),'fitting_only':True,'family':FAMILY}
    policies={}
    for mode in ('context','current'):
        calibration=data_for_gate(groups['gate_fit'],ranker,mode,heads)
        cal=discourse.calibrate(calibration)
        audit[mode]={'gate_fit_witnesses':len(calibration),'temperature':cal.temperature,
                     'gate_fit_observation_mass':sum(w for _,_,w in calibration)}
        train=list(plans(groups['rank_fit'],heads,lock,ranker,cal,mode))
        matched=refit_trippy(train,heads)
        policies[mode]=(cal,matched)
        print(mode,audit[mode],flush=True)
    with atomic_binary(args.output/'development-heads.joblib',replace=False) as f:
        joblib.dump((ranker,policies),f,compress=3)
    atomic_json(args.output/'development-freeze.json',{**audit,'heads':sha(args.output/'development-heads.joblib'),
                'implementation':sha(discourse.__file__),'runner':sha(__file__)})
    for fold in ('gate_fit','select'):
        items=groups[fold]
        old_rows=[base.engine.tally(*case,*heads,lock['read_floor'],(.25,),prepared=prep)[.25] for case,prep,_ in items]
        for mode,(cal,matched) in policies.items():
            rows,scores=replay(items,heads,lock,ranker,cal,mode,matched,old_rows,split['roster'][fold])
            atomic_json(args.output/f'{fold}-{mode}.json',scores)
            base.prev.prior.dev.write_records(args.output/f'{fold}-{mode}-rows.json.gz',rows)
            print(fold,mode,scores['scores_percent']['candidate'],scores['audit'],flush=True)


if __name__=='__main__':
    main()
