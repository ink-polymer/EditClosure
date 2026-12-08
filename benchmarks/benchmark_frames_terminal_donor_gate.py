"""Cross-fit one-read verification of historical donors in a public terminal plan."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from experiments.io import atomic_binary, atomic_json, sha
from . import audit_frames_terminal_donors as audit
from . import edit_closure_frames_pair_response as channel

study, prev, engine = audit.study, audit.prev, audit.engine
ARMS = audit.ARMS
ROOT = audit.ROOT/'verified-donor'
FAMILY = audit.FAMILY + 128
MODES = ('terminal_donor', 'prior_only')


@dataclass
class Link:
    ids: list
    start: int
    prior: np.ndarray
    public: np.ndarray
    choices: dict
    truth: int
    weight: float


def public_design(pub, plan, q, neutral, priors, k, field, alpha):
    slots = audit.active_donors(plan, q, neutral)
    other = {s:f for s,f in slots.items() if s!=q[1]}
    totals = Counter(other.values())
    owner = q[0]
    records = []
    for i,link in enumerate(pub.links):
        source = priors[pub.key,i]
        ids, start, p = source['ids'], source['start'], np.asarray(source['p'])
        assert source['fold']==k and ids == [0,*pub.frames]
        row = []
        for f in ids:
            votes = sum(v==f for s,v in other.items() if s in link.cues)
            features = np.array([np.log1p(totals[f]), totals[f]/max(1,len(other)), bool(votes),
                                 totals[f]>0 and f==start, totals[f]>0 and f==owner],dtype=float)
            row.append(np.concatenate([features,*(features*(link.action==a) for a in ('switch_frame','request_compare','inform'))]))
        choices = {}
        for mode in MODES:
            possible = [j for j,f in enumerate(ids) if f and f!=start and (f,q[1]) in pub.menu
                        and pub.bank[f].get(q[1]) and (mode!='terminal_donor' or totals[f]>0)]
            if not possible:
                continue
            def priority(j):
                f=ids[j]
                if mode=='prior_only':
                    return (p[j],-j)
                return (row[j][2], totals[f], p[j], -j)
            best = max(possible, key=priority)
            donor = ids[best]
            literal = pub.bank[donor][q[1]]
            if literal not in field.values:
                # For an imputed literal inside the open class its exact clean
                # mass is not specified. This probe makes no nomination.
                continue
            bg = float(field.background[field.column(literal)])
            background = np.array([1-bg,bg])
            noise = float(literal in alpha)/len(alpha)
            nu = np.array([1-noise,noise])
            agrees = bool(set(literal) & set(link.cues.get(q[1], ())))
            source_x = []
            for j,f in enumerate(ids):
                resident = pub.bank.get(f,{}).get(q[1],())
                identity = np.array([1., f==donor, f==start, f==owner, not f, literal==resident,
                                     donor==owner, literal==neutral, agrees, bg],dtype=float)
                typed = identity[1:6]
                lineage = row[j][:5] if mode=='terminal_donor' else np.zeros(5)
                source_x.append(np.r_[identity,typed*agrees,typed*(donor==owner),typed*(literal==neutral),
                                      typed*(link.action=='switch_frame'),typed*(link.action=='request_compare'),
                                      lineage,lineage*(literal==resident)])
            x = np.asarray(source_x)
            choices[mode] = (np.stack([np.zeros_like(x),x],axis=1),background,nu,best,literal)
        records.append((ids,ids.index(start),p,np.asarray(row),choices))
    return records


def fit_prior(rows):
    x=np.vstack([r.public for r in rows])
    logp=np.log(np.maximum(np.concatenate([r.prior for r in rows]),1e-30))
    sizes=np.array([len(r.ids) for r in rows])
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    group=np.repeat(np.arange(len(rows)),sizes)
    y=starts+np.array([r.truth for r in rows]); weights=np.array([r.weight for r in rows])
    def loss(w):
        score=logp+x@w
        exp=np.exp(score-np.maximum.reduceat(score,starts)[group])
        probs=exp/np.add.reduceat(exp,starts)[group]
        nll=-(weights@np.log(probs[y]))+w@w
        probs[y]-=1
        return nll,x.T@(weights[group]*probs)+2*w
    sol=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-11})
    if not sol.success:
        raise ValueError(sol.message)
    return sol.x


def prior(row, coefficient):
    if coefficient is None:
        return row.prior
    return softmax(np.log(np.maximum(row.prior,1e-30))+row.public@coefficient)


def proposal(row, mode, public_head, report_head):
    x,h,nu,best,literal = row.choices[mode]
    p=prior(row,public_head)
    law=.75*channel.predict(x,h,report_head)+.25*nu
    joint=p[:,None]*law
    posterior=(joint/joint.sum(axis=0)).T
    np.testing.assert_allclose(joint.sum(axis=1),p,atol=1e-12)
    gap=posterior[:,best]-posterior[:,row.start]
    active=(gap>.25)&(p[best]-p[row.start]<=.25)&(posterior.argmax(axis=1)==best)
    return prev.identity.binary.Probe(prev.identity.binary.Agreement(literal),row.ids,posterior,
        np.where(active,row.ids[best],row.ids[row.start]),np.where(active,gap,0))


def prepare(args,roster,assets):
    h,_,_,_,saved,vocab,_,_,_=assets
    priors={(tuple(r['key']),r['i']):r for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    originals=prev.read(study.PARENT/'rows.json')
    records={}
    for rec,old,key in zip(prev.audit.records(args.inputs),originals,roster,strict=True):
        pub,past,turn=rec[0].original[0]
        assert list(pub.key)==key==old['key']
        if not pub.links:
            continue
        k=prev.base.run.partition(key[0]);q=tuple(old['chosen']['q'])
        fresh,alpha,decode=audit.public_decoder(rec,q,assets)
        neutral=fresh.bank[q[0]].get(q[1],())
        plan=decode(neutral)['candidate'][0]
        field=prev.identity.field_values(pub,q,rec[3],saved[k][0],alpha)
        public=public_design(fresh,plan,q,neutral,priors,k,field,alpha)
        # The publicly nominated donor and verification test are fixed above.
        factual=prev.base.run.base.prev.native.read_log(past,q)
        labels=prev.base.run.base.prev.native.target(turn,pub)[1]
        records[pub.key]=k,factual,[Link(*r,r[0].index(y),1/len(public)) for r,y in zip(public,labels,strict=True)]
    return records


def train(records):
    groups=defaultdict(list)
    for key,(k,factual,rows) in records.items():
        groups[k].append((key,factual,rows))
    ds=[{k[0] for k,_,_ in groups[j]} for j in range(3)]
    assert all(ds[k].isdisjoint(ds[(k+1)%3]) for k in range(3))
    probes={};heads={}
    for k in range(3):
        fit_pub=groups[(k+1)%3];fit_read=groups[(k+2)%3]
        for mode in MODES:
            estimator=fit_prior([r for _,_,rs in fit_pub for r in rs]) if mode=='terminal_donor' else None
            samples=[]
            for _,factual,rows in fit_read:
                for r in rows:
                    if mode in r.choices:
                        x,h,nu,_,v=r.choices[mode]
                        samples.append((x,h,prior(r,estimator),nu,r.truth,int(factual==v),r.weight))
            coef=channel.train(samples)
            heads[k,mode]=dict(public=estimator,channel=coef,samples=len(samples))
            for key,_,rows in groups[k]:
                probes[key,mode]={i:proposal(r,mode,estimator,coef) for i,r in enumerate(rows) if mode in r.choices}
    return heads,probes


def compare(rec,old,q,probes,assets):
    h,reader,fitted,native,saved,vocab,prior_table,state,heads=assets
    frame,_,_,local=study.design.public_record(rec)
    original,past,turn=rec[0].original[0]
    alpha=vocab.get(q[1],{()}); truth=prev.base.run.base.prev.native.target(turn,original)
    clean=prev.base.run.base.prev.native.read_log(past,q)
    k=prev.base.run.partition(original.key[0])
    totals={m:{a:np.array(old['counts'][a]) for a in ARMS} for m in MODES}
    summary=defaultdict(Counter)
    active={v:{m:{i:b for i,b in probes[m].items() if b.delta[b.field.column(v)]>.25} for m in MODES}
            for v in sorted(alpha|{clean})}
    active={v:items for v,items in active.items() if any(items.values())}
    if active:
        _,legacy,_=prev.old.menu.proposals(frame,q,local,*saved[k][:2],alpha)
        spec=study.model.questions(frame,local).get(q)
        new,_=study.model.probe((frame,q,None,local),spec,prior_table,heads[(k+1)%3],alpha)
        fresh,_=prev.snapshot.mem.new_frame(frame,q,local,fitted,h)
        (pub,_,_),addr,prep,*_=fresh.original
        assert addr==q
        compiled=prev.base.ENGINE.compile_one(pub,h[0],h[1],h[3],h[4],h[5],.30,trip=True,prepared=prep,address=q)
        sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
        embed=h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
        def decode(v,raw):
            return prev.identity.binary.decoded(pub,q,v,raw,fresh,h,reader,embed,state)
        for v,modes in active.items():
            raw,_=prev.base.exp.amend(pub,q,v,compiled[2](v),prep,fresh.ordering[1],sensors,h)
            for items in (enumerate(legacy),new.items()):
                for i,b in items:
                    if b.delta[b.field.column(v)]>.25:
                        raw=prev.base.replace_switch(pub,q,v,prep,raw,b,i,h)
            prior_plans=decode(v,raw)
            for m,items in modes.items():
                if not items:
                    continue
                revised=raw
                for i,b in items.items():
                    revised=prev.base.replace_switch(pub,q,v,prep,revised,b,i,h)
                updated=decode(v,revised)
                summary[m]['reports']+=1
                summary[m]['factual_proposals']+=int(v==clean)*len(items)
                for a in ARMS:
                    old_hits,_,old_refs=prev.audit.count(prior_plans[a],q,v,truth)
                    new_hits,_,new_refs=prev.audit.count(updated[a],q,v,truth)
                    if v==clean:
                        assert old_hits==old['counts'][a][0]
                        if a=='candidate':
                            for left,right,y in zip(old_refs,new_refs,truth[1],strict=True):
                                if y and left!=right:
                                    summary[m]['helped']+=int(y==right)
                                    summary[m]['harmed']+=int(y==left)
                    totals[m][a]+=np.outer([v==clean,v in alpha],np.subtract(new_hits,old_hits))
    return {m:{a:c.tolist() for a,c in cells.items()} for m,cells in totals.items()},summary


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','weights','cache'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    roster=engine.run.ranking.check_inputs(args)
    lock=ROOT/'protocol.json'
    spec=dict(code=sha(__file__),parent=sha(study.PARENT/'scores.json'),coverage=sha(audit.ROOT/'diagnostic.json'),
        thresholds=prev.read(study.PARENT/'protocol.json')['thresholds'],draws=500000,family=FAMILY,
        method='Decode the original registered address with its resident estimate, using no factual log. Among nonincumbent donors of other nonempty slots with a visible value for the queried field, nominate one by reference-cue coverage, total provenance votes and existing prior. The single paid answer tests equality to that publicly nominated value. Learn a public source prior with donor counts, then fit the binary noisy response likelihood. Require the nominated source to be global posterior MAP and newly clear the original .25 gap over the locked source. Share the resulting posterior with the independent and TripPy adaptations. Use native closed state redecoding and the original .02 state guard.',
        control='Ablation nominates the best previous-prior candidate with a visible field, without terminal donor features. Retain original native controls as separate comparators. Dropping the response makes the posterior identical to the public prior and grants no switch.',
        split='For each rank_fit evaluation rotation fit public donor prior on the next dialogue rotation and likelihood on the remaining rotation. Use the registered one-address factual outcome and the known uniform replacement law. Inherited components retain their training history; only development evidence.')
    if not lock.exists():
        atomic_json(lock,spec)
    assert prev.read(lock)==spec
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    records=prepare(args,roster,assets)
    heads,probes=train(records)
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:
        joblib.dump(heads,f)
    decisions={m:[] for m in MODES}
    for (key,m),plans in probes.items():
        decisions[m].extend(dict(key=list(key),i=i,donor=records[key][2][i].ids[records[key][2][i].choices[m][3]],
            literal=b.field.value, margins=b.delta.tolist(),predicted=b.predicted.tolist()) for i,b in plans.items())
    atomic_json(ROOT/'decision-lock.json',dict(heads=sha(ROOT/'heads.joblib'),protocol=sha(lock),decisions=decisions))
    rows=[];units=[];matrices=defaultdict(list);diagnostics=defaultdict(Counter)
    previous={tuple(r['key']):r for k in range(3) for r in prev.read(audit.admission.ROOT/f'fold-{k}.json')}
    controls=[*ARMS[1:],'previous_reply','previous_admission',*['native_'+a for a in ARMS[1:]]]
    for rec,old,key in zip(prev.audit.records(args.inputs),prev.read(study.PARENT/'rows.json'),roster,strict=True):
        here=tuple(key);source=rec[0].original[0][0]
        assert here==source.key==tuple(old['key'])
        base=old['chosen'];q=tuple(base['q'])
        if here in records:
            cells,diag=compare(rec,base,q,{m:probes[here,m] for m in MODES},assets)
        else:
            cells={m:base['counts'] for m in MODES};diag={}
        units.append(dict(key=[(key[0],)],endpoints=old['labels']))
        rows.append(dict(key=key,q=q,n=base['n'],labels=old['labels'],counts=cells,diagnostics=diag))
        for m in MODES:
            diagnostics[m].update(diag.get(m,{}))
            scores=[*[cells[m][a] for a in ARMS],base['counts']['candidate'],previous[here]['counts']['agreement'],
                    *[base['counts'][a] for a in ARMS[1:]]]
            matrices[m].append([engine.point(c,base['n']) for c in scores])
    atomic_json(ROOT/'rows.json',rows)
    stats={}
    for m,values in matrices.items():
        stats[m]=prev.audit.stats.comparisons(units,np.asarray(values,dtype=float),
                    dict(metrics=['state','copy_source'],controls=controls),FAMILY)
    ablation=np.asarray([[matrices[m][j][0] for m in MODES] for j in range(len(rows))],dtype=float)
    difference=prev.audit.stats.comparisons(units,ablation,dict(metrics=['state','copy_source'],controls=['prior_only']),FAMILY)
    atomic_json(ROOT/'scores.json',dict(scores=stats,diagnostic=diagnostics,donor_minus_prior=difference,
        dialogues=len({r['key'][0] for r in rows}),frames=len(rows),rows=sha(ROOT/'rows.json'),decisions=sha(ROOT/'decision-lock.json')))
    print('Evaluated both verification policies on',len(rows),'frames',flush=True)


if __name__=='__main__':
    main()
