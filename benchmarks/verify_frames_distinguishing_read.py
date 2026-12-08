"""Check matched one-read interventions, conditional report frequencies, and address ceilings."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from . import benchmark_frames_report_owner as owner
from . import certify_frames_source_ceiling as ceiling

route,prev,engine,study=owner.route,owner.prev,owner.engine,owner.study
ARMS=route.donor.ARMS
ROOT=owner.ROOT
FAMILY=owner.FAMILY+128


def direct_decoder(rec,q,assets):
    h, reader, fitted, native, saved, vocab, _, state, _=assets
    frame, _, _, local=study.design.public_record(rec)
    k=prev.base.run.partition(frame.original[0][0].key[0])
    fresh,_=prev.snapshot.mem.new_frame(frame,q,local,fitted,h)
    (pub,empty_history,empty_target),addr,prep,*_=fresh.original
    assert empty_history is empty_target is None and addr==q
    alpha=vocab.get(q[1],{()})
    _,legacy,_=prev.old.menu.proposals(frame,q,local,*saved[k][:2],alpha)
    compile_value=prev.base.ENGINE.compile_one(pub,h[0],h[1],h[3],h[4],h[5],.30,
                  trip=True,prepared=prep,address=q)[2]
    sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    embed=h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    def decode(v,probes):
        raw,_=prev.base.exp.amend(pub,q,v,compile_value(v),prep,fresh.ordering[1],sensors,h)
        for options in (enumerate(legacy),probes.items()):
            for i,b in options:
                if b.delta[b.field.column(v)]>.25:
                    raw=prev.base.replace_switch(pub,q,v,prep,raw,b,i,h)
        return prev.identity.binary.decoded(pub,q,v,raw,fresh,h,reader,embed,state)
    return decode


def points(c,n):
    return tuple(Fraction(3*n*a+b,4*n) for a,b in zip(c[0],c[1],strict=True))


def check_predictions(menus,original,logs,training,heads):
    gates,routers=heads
    truth={tuple(r['key']):r for r in training}
    by_fold=defaultdict(list)
    for opts,r,log in zip(menus,original,logs,strict=True):
        k=r['rotation'];key=tuple(r['key']);j=log['j']
        assert j==engine.random_index(key,'frames-two-owner-field-20261207',len(opts))
        if len(opts)==1:continue
        t=truth[key];assert t['j']==j and t['q']==log['q']==list(opts[j]['q'])
        cc=t['counts'];u=points(cc['candidate'],t['n'])[1]-points(cc['fixed_plan'],t['n'])[1]
        assert Fraction(t['reward'])==u
        _,a=route.features(opts[0],gates[(k-1)%3]);_,b=route.features(opts[1],gates[(k-1)%3])
        direct=b['gain']-a['gain']
        # Independent scalar Horvitz-Thompson contrast with public control variates.
        estimates=[a['gain'],b['gain']]
        estimates[j]+=2*(float(u)-estimates[j])
        by_fold[k].append((key,route.action_features(a,b),estimates[1]-estimates[0]-direct))
    predictions={}
    for k in range(3):
        vec,model=routers[k];fit=by_fold[(k+2)%3]
        x=vec.transform([f for _,f,_ in fit]).toarray();y=np.array([v for _,_,v in fit])
        mean=x.mean(axis=0);xc=x-mean
        coef=np.linalg.solve(xc.T@xc+3*np.eye(x.shape[1]),xc.T@(y-y.mean()))
        train_ids={key[0] for key,_,_ in fit};gate_ids={r['key'][0] for r in original if r['rotation']==(k+1)%3}
        assert train_ids.isdisjoint(gate_ids)
        for opts,r in zip(menus,original,strict=True):
            if r['rotation']!=k or len(opts)==1:continue
            assert r['key'][0] not in train_ids|gate_ids
            _,a=route.features(opts[0],gates[(k+1)%3]);_,b=route.features(opts[1],gates[(k+1)%3])
            xx=vec.transform([route.action_features(a,b)]).toarray()[0]
            predictions[tuple(r['key'])]=float(b['gain']-a['gain']+(xx-mean)@coef+y.mean())
    return predictions


def main(args):
    roster=engine.run.ranking.check_inputs(args)
    original=prev.read(prev.old.ROOT/'rows.json')
    rows=prev.read(ROOT/'rows.json');receipt=prev.read(ROOT/'scores.json')
    assert sha(ROOT/'rows.json')==receipt['rows'] and sha(ROOT/'choices.json')==receipt['choices']
    choices=prev.read(ROOT/'choices.json')
    assert sha(ROOT/'models.joblib')==choices['model'] and sha(ROOT/'training.json')==choices['training']
    assert sha(route.ROOT/'logged.json')==choices['schedule']
    records=list(prev.audit.records(args.inputs))
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    fork=engine.run.ranking.ROOT
    assert sha(fork/'public-priors.json')==prev.read(fork/'public-scores.json')['priors']
    priors={(tuple(r['key']),r['i']):{s:r[s] for s in ('ids','start','p','fold')} for r in prev.read(fork/'public-priors.json')}
    heads=joblib.load(ROOT/'models.joblib')
    nframes=len(rows);units=[];matrix=[];clusters=defaultdict(Counter);summed=defaultdict(Fraction)
    checked=Counter();observed=defaultdict(Counter);details=[];menus=[];diagnostics=Counter()
    names=[*ARMS[1:],'own_anchor','own_anchor_preserving_state']
    physical=Counter()
    for rec,key,r,old,decision in zip(records,roster,rows,original,choices['choices'],strict=True):
        assert list(rec[0].original[0][0].key)==key==r['key']==old['key']==decision['key']
        pub,past,turn=rec[0].original[0]
        gold=prev.base.run.base.prev.native.target(turn,pub)
        opts=route.address_tests(rec,tuple(old['q']),assets,priors)
        for a in opts:
            for i,t in a['tests'].items():a['tests'][i]=owner.add_owner_features(t,a['q'])
        menus.append(opts)
        vals=[];report_refs=[];indices=[]
        den=r['labels'];d=key[0];k=old['rotation']
        units.append(dict(key=[(d,)],endpoints=den));clusters[d]['labels']+=den
        for j,(opt,o) in enumerate(zip(opts,r['options'],strict=True)):
            q=opt['q'];n=o['n'];assert tuple(o['q'])==q and not (j and tuple(old['q'])==q)
            one=route.locked_record(rec,q)[0].original[0][1]
            assert len(one)==1 and set(one[0]['info'])=={q[1]} and one[0]['frame_id']==q[0]
            real=prev.base.run.base.prev.native.read_log(one,q)
            alpha=assets[5].get(q[1],{()});assert n==len(alpha)
            probes={}
            for i,t in opt['tests'].items():
                ids=t['ids'];inc=ids[t['start']];alt=ids[t['best']];c=t['c']
                assert c.alternative and c.incumbent and c.alternative!=c.incumbent
                assert q[0] in (alt,inc)
                direct=softmax(np.log(np.maximum(t['h'],1e-15))[None,:]+t['x']@heads[0][(k+1)%3],axis=1)
                joint=t['p'][:,None]*(.75*direct+.25*t['nu']);post=joint.T/joint.sum(axis=0)[:,None]
                b,_=route.posterior(t,heads[0][(k+1)%3])
                np.testing.assert_allclose(post,b.posterior,atol=1e-12)
                np.testing.assert_allclose(post.T@joint.sum(axis=0),t['p'],atol=1e-12)
                assert np.allclose(np.bincount([c.column(v) for v in alpha],minlength=3)/n,t['nu'])
                probes[i]=b;checked['source_tests']+=1
                if j==1 and gold[1][i]:
                    who='alt' if q[0]==alt else 'inc'
                    referent='alt' if gold[1][i]==alt else 'inc' if gold[1][i]==inc else 'other'
                    own_bin=0 if who=='alt' else 1
                    tag=(who,referent)
                    observed[tag]['n']+=1
                    observed[tag]['match_owner']+=int(c.column(real)==own_bin)
                    observed[tag]['expected_match_owner']+=Fraction(3*int(c.column(real)==own_bin),4)+Fraction(sum(c.column(v)==own_bin for v in alpha),4*n)
                    if referent!='other':
                        observed[tag]['clusters_'+d]=1
                        physical[d,who,referent,'n']+=1
                        physical[d,who,referent,'correct']+=int(c.column(real)==own_bin)
            action=sum((b.delta>.25).any() for b in probes.values())
            # A deterministic sample of addresses gets full ungrouped native replay.
            # All factual source vectors for the competing-address frames are verified.
            exhaustive=bool(den and engine.random_index(tuple(key)+(j,), 'diagnostic-concrete-check',97)==0)
            if den and (len(opts)>1 or exhaustive):
                decode=direct_decoder(rec,q,assets)
                plan=decode(real,probes)
                refs={}
                for arm in ARMS:
                    pair,_,refs[arm]=prev.audit.count(plan[arm],q,real,gold)
                    assert pair==o['counts'][arm][0],(key,q,arm,pair,o['counts'][arm][0])
                report_refs.append(refs);checked['factual_addresses']+=1
                check_values=alpha if exhaustive else {v for v in alpha if any(b.delta[b.field.column(v)]>.25 for b in probes.values())}
                uniform={arm:np.zeros(2,dtype=int) for arm in ARMS}
                for v in check_values:
                    pl=plan if v==real else decode(v,probes)
                    for arm in ARMS:
                        pair,_,_=prev.audit.count(pl[arm],q,v,gold)
                        uniform[arm]+=pair
                    if action and any(b.delta[b.field.column(v)]>.25 for b in probes.values()):
                        before=decode(v,{})
                        for i,(a0,a1) in enumerate(zip(before['trippy_mpnet'][1],pl['trippy_mpnet'][1],strict=True)):
                            licensed=i in probes and probes[i].delta[probes[i].field.column(v)]>.25
                            checked['unlicensed_trippy_changes']+=int(a0!=a1 and not licensed)
                if exhaustive:
                    for arm in ARMS:np.testing.assert_array_equal(uniform[arm],o['counts'][arm][1])
                    checked['fully_enumerated_addresses']+=1;checked['ungrouped_uniform_values']+=len(alpha)
            vals.append({a:points(o['counts'][a],n) for a in ARMS})
        first=vals[0]['candidate']
        if len(vals)==2:
            assert vals[1]['fixed_plan'][1]==vals[0]['fixed_plan'][1]
            g=vals[1]['candidate'][1]-first[1]
            diagnostics['forced_positive' if g>0 else 'forced_negative' if g<0 else 'forced_equal']+=1
            if den:
                for i,y in enumerate(gold[1]):
                    if not y:continue
                    l=report_refs[0]['candidate'][i];rr=report_refs[1]['candidate'][i]
                    if (l==y)==(rr==y):continue
                    tag='helped' if y==rr else 'harmed'
                    diagnostics['clean_'+tag]+=1
                    diagnostics['clean_'+tag+'_all_controls_wrong_at_anchor']+=int(all(report_refs[0][a][i]!=y for a in ARMS[1:]))
                    if tag=='helped':
                        correct_methods=[a for a in ARMS[1:] if report_refs[1][a][i]==y]
                        diagnostics['clean_helped_also_independent_and_trippy']+=int(all(a in correct_methods for a in ARMS[2:]))
                        diagnostics['clean_helped_only_candidate']+=int(not correct_methods)
                    details.append(dict(key=key,i=i,action=pub.links[i].action,change=tag,
                        anchor_sources={a:report_refs[0][a][i] for a in ARMS},alternate_sources={a:report_refs[1][a][i] for a in ARMS},gold=y))
        upper=[]
        for control in names:
            delta=[]
            for v in vals:
                other=v[control] if control in ARMS else first
                if control.endswith('preserving_state') and v['candidate'][0]<first[0]:continue
                delta.append(tuple(x-y for x,y in zip(v['candidate'],other,strict=True)))
            maxes=[max(ab[t] for ab in delta) for t in range(2)]
            upper.append([-float(x) for x in maxes]);clusters[d][control]+=maxes[1]
        matrix.append([[0.,0.],*upper])
        for arm in ARMS:
            for t,u in enumerate(vals[r['chosen']][arm]):summed[arm,t]+=u
    logs=prev.read(route.ROOT/'logged.json');training=prev.read(ROOT/'training.json')
    predictions=check_predictions(menus,original,logs,training,heads)
    for r in choices['choices']:
        pred=predictions.get(tuple(r['key']))
        if pred is None:assert r['estimate'] is None and r['chosen']==0
        else:
            np.testing.assert_allclose(pred,r['estimate'],rtol=0,atol=2e-8)
            assert r['chosen']==int(pred>.30)
    for t,metric in enumerate(('state','copy_source')):
        sc=receipt['scores']['gated_router'][metric];den=sc['denominator']
        for arm in ARMS:
            pts=sc['candidate_pct'] if arm=='candidate' else sc['comparisons'][arm]['baseline_pct']
            np.testing.assert_allclose(float(100*summed[arm,t]/den),pts,rtol=0,atol=1e-10)
    oracle=owner.measures(units,matrix,names)
    proofs={};labeled=sum(c['labels']>0 for c in clusters.values())
    for arm in ARMS[1:]:
        vals=[c[arm] for c in clusters.values()]
        proofs[arm]=ceiling.witness(vals,labeled,Fraction(1,40*FAMILY))
        np.testing.assert_allclose(float(sum(vals)*100/sum(c['labels'] for c in clusters.values())),
            oracle['copy_source']['comparisons'][arm]['delta_pp'],atol=1e-12,rtol=0)
    # Descriptive conditional frequencies. Each frame contributes at most one
    # alternative address; several annotated links may share its answer.
    tables={}
    for (side,label),z in observed.items():
        tables[side+'_'+label]=dict(n=z['n'],matches=z['match_owner'],expected=float(z['expected_match_owner']),
                                     dialogues=sum(a.startswith('clusters_') for a in z) if label!='other' else None)
    atomic_json(ROOT/'verification.json',dict(scores=sha(ROOT/'scores.json'),code=sha(__file__),checked=checked,
        frames=nframes,dialogues=len(clusters),labels=sum(c['labels'] for c in clusters.values()),
        prediction_range=[min(predictions.values()),max(predictions.values())],forced_routing=diagnostics,
        clean_changes=details,report_matches_owner=tables,oracle=oracle,certificates=proofs,family=FAMILY))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for arg in ('inputs','archive','weights','cache'):parser.add_argument('--'+arg,type=Path,required=True)
    main(parser.parse_args())
