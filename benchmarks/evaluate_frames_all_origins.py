"""Search all legal single reads with the frozen writer channel; score only the committed read."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json,sha
from . import benchmark_frames_snapshot_origin as run


ROOT=run.ROOT
FAMILY=run.FAMILY+128


def predict(pub,local,infos,q,table,ledger,assets,gate):
    owner,slot=q; captures,support=table
    probes={}; noms=[]; winners=[]
    peak=0.; gain=0.
    if not support or not infos:
        return probes,dict(gain=0.,peak=0.,slot=slot,links=0),[set() for _ in infos],[set() for _ in infos]
    k=run.prev.base.run.partition(pub.key[0]);alpha=assets[5].get(slot,{()})
    field=run.prev.identity.field_values(pub,q,local,assets[4][k][0],alpha)
    values=field.values; ids=infos[0]['ids']; M=len(values); N=len(ids)
    valid=np.array([bool(v) for v in values])
    older=captures.get(owner)
    base=np.zeros((N,M,11))
    for idx,g in enumerate(ids):
        z=captures.get(g)
        for j,v in enumerate(values):
            match=bool(v and z and z.value==v)
            base[idx,j]=[match,bool(v and g in ledger.writers.get((slot,v),())),
                         bool(v and older and v==older.value and older.writer==g),
                         match and z.writer!=g,match and z.writer==g,bool(v and g and g in support.get(v,())),
                         match and z.turn>=pub.created[owner],bool(v and g and pub.bank[g].get(slot)==v),
                         False,g==owner,g==0]
    for i,(link,info) in enumerate(zip(pub.links,infos,strict=True)):
        assert ids==info['ids']
        p=np.array(info['p']);inc=ids.index(info['start'])
        role=base.copy()
        role[inc,:,8]=1.;role[inc,:,5]=0.
        allowed=role[:,:,5].astype(bool)
        noms.append({ids[a] for a in np.flatnonzero(allowed.any(axis=1))})
        if not noms[-1]:
            winners.append(set());continue
        cue=set(link.cues.get(slot,()))
        visible=np.array([[1.,bool(v and cue.intersection(v)),bool(v and v==pub.bank[owner].get(slot)),
                           len(support.get(v,()))==1,link.action=='switch_frame',link.action=='request_compare',
                           link.action in ('affirm','negate'),v is None,not v] for v in values],dtype=float)
        logits=np.einsum('nmr,rv,mv->nm',role,gate.reshape(11,9),visible,optimize=True)
        clean=softmax(logits+np.log(np.maximum(field.background,1e-15)),axis=1)
        joint=p[:,None]*(.75*clean+.25*field.noise);mass=joint.sum(axis=0)
        post=(joint/mass).T
        col=np.arange(M);idx=post.argmax(axis=1)
        margin=post[col,idx]-post[:,inc]
        admit=allowed[idx,col] & valid & (margin>.25) & (p[idx]-p[inc]<=.25)
        delta=np.where(admit,margin,0.)
        predicted=np.where(admit,np.asarray(ids)[idx],ids[inc])
        probes[i]=run.prev.identity.binary.Probe(field,ids,post,predicted,delta)
        winners.append(set(int(x) for x in predicted[admit]))
        gain+=float(mass@delta);peak=max(peak,float(delta.max()))
    return probes,dict(gain=gain,peak=peak,slot=slot,links=len(probes)),noms,winners


def setup(record, priors):
    frame,_,_,local=run.study.design.public_record(record)
    pub,h,y=frame.original[0];assert h is y is None
    info=[priors[pub.key,i] for i in range(len(pub.links))]
    ledger=run.model.Ledger(pub,local)
    tables={s:run.model.catalog(pub,ledger,s) for s in {s for _,s in pub.menu}} if info else {}
    return pub,local,info,ledger,tables


def freeze(args):
    roster,priors,assets,parents=run.inputs(args)
    headfile=ROOT/'heads.joblib';lock=run.prev.read(ROOT/'choices.json')
    assert sha(headfile)==lock['head']
    gates,routers=joblib.load(headfile)
    out=[];tested=0
    for rec,key,r,old in zip(run.records_for_fit(args),roster,parents,lock['choices'],strict=True):
        pub,local,info,ledger,tables=setup(rec,priors);q0=tuple(r['q']);k=r['rotation']
        assert key==list(pub.key)==r['key']==old['key']
        all_ids=[set() for _ in info];all_allowed=[set() for _ in info]
        options=run.model.options(rec,q0,assets,priors)
        original={o['q']:run.model.proposals(o,gates[(k+1)%3]) for o in options}
        forecasts={};licensed_addr=0
        for q in (pub.menu if info else [q0]):
            p,f,ids,accept=predict(pub,local,info,q,tables.get(q[1],({},{})),ledger,assets,gates[(k+1)%3])
            if q in original:
                pp,ff=original[q]
                assert set(p)==set(pp) and f['links']==ff['links'] and f['slot']==ff['slot']
                np.testing.assert_allclose([f['gain'],f['peak']],[ff['gain'],ff['peak']],atol=1e-12)
                for i,b in p.items():
                    np.testing.assert_allclose(pp[i].posterior,b.posterior,atol=1e-12)
                    np.testing.assert_array_equal(pp[i].predicted,b.predicted)
                tested+=1
            licensed_addr+=int(any(accept))
            for i in range(len(info)):
                all_ids[i].update(ids[i]);all_allowed[i].update(accept[i])
            forecasts[q]=f
        alts=sorted(set(forecasts)-{q0})
        best=q0;top=None;seconddiff=None
        if alts:
            base=forecasts[q0]
            vec,reg=routers[k]
            feats=[run.route.action_features(base,forecasts[q]) for q in alts]
            estimates=reg.predict(vec.transform(feats))+[forecasts[q]['gain']-base['gain'] for q in alts]
            if len(options)==2:
                seconddiff=float(estimates[alts.index(options[1]['q'])])
                assert abs(seconddiff-old['prediction'])<1e-9
            j=int(estimates.argmax());top=float(estimates[j])
            if top>.30:best=alts[j]
        out.append(dict(key=key,q=best,anchor=q0,two=[o['q'] for o in options],max_gain=top,
                        legal=len(pub.menu),searched=len(forecasts),addresses_with_license=licensed_addr,
                        candidate_ids=[sorted(v) for v in all_ids],licensed_ids=[sorted(v) for v in all_allowed]))
    atomic_json(ROOT/'all-address-choices.json',dict(code=sha(__file__),protocol=sha(ROOT/'all-address-protocol.json'),
        parent=sha(ROOT/'choices.json'),verified_original_addresses=tested,choices=out))
    print('Frozen all-address policy.',flush=True)


def score(args):
    roster,priors,assets,parents=run.inputs(args)
    frozen=run.prev.read(ROOT/'all-address-choices.json')
    assert sha(__file__)==frozen['code'] and sha(ROOT/'all-address-protocol.json')==frozen['protocol']
    gates,_=joblib.load(ROOT/'heads.joblib')
    errors={tuple(x['key']):x['details'] for x in run.prev.read(run.prev.ROOT/'source-opportunities/observations.json')}
    cover=defaultdict(Counter)
    rows=[];units=[];matrix=[];diag=Counter()
    for rec,c,r,key in zip(run.records_for_fit(args),frozen['choices'],parents,roster,strict=True):
        pub,local,info,ledger,tables=setup(rec,priors)
        q=tuple(c['q']);k=r['rotation']
        assert list(pub.key)==c['key']==r['key']==key and q in pub.menu
        probes,_,_,_=predict(pub,local,info,q,tables.get(q[1],({},{})),ledger,assets,gates[(k+1)%3])
        o=run.route.run_action(rec,r,dict(q=q),probes,assets)
        diag.update(o['changes'])
        for z in errors.get(pub.key,()):
            if z['right_methods']:continue
            i=z['position'];y=z['source']
            for g in ('all',z['action']):
                cover[g].update(total=1,possible=int(y in c['candidate_ids'][i]),
                                can_cross=int(y in c['licensed_ids'][i]))
        rows.append(dict(key=key,labels=r['endpoints'],**o))
        matrix.append([*[run.engine.point(o['counts'][a],o['n']) for a in run.ARMS],
                      run.engine.point(r['counts']['candidate'],r['alphabet']),
                      run.engine.point(o['original']['candidate'],o['n'])])
        units.append(dict(key=[(key[0],)],endpoints=r['endpoints']))
    atomic_json(ROOT/'all-address-rows.json',rows)
    scores=run.prev.audit.stats.comparisons(units,np.asarray(matrix,dtype=float),dict(metrics=['state','copy_source'],
                                  controls=[*run.ARMS[1:],'retained_system','same_address_without_origin']),FAMILY)
    atomic_json(ROOT/'all-address-scores.json',dict(family=FAMILY,metrics=scores,coverage=dict(cover),
            diagnostics=dict(diag),choices=sha(ROOT/'all-address-choices.json'),rows=sha(ROOT/'all-address-rows.json')))
    print(ROOT/'all-address-scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=('all','freeze','score'),default='all')
    args=parser.parse_args()
    if args.phase in ('all','freeze'):freeze(args)
    if args.phase in ('all','score'):score(args)
