"""Admit a response-caused crossing in the shared source scores before closed state decoding."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from experiments.io import atomic_json,sha
from . import audit_frames_reply_address_oracle as oracle
from . import benchmark_frames_plan_value as study

engine,prev,model=study.engine,study.prev,study.model
ROOT=study.ROOT/'shared-score-admission'
FAMILY=oracle.FAMILY+128
VARIANTS=('agreement','with_rules','without_rules')
CONTROLS=(*engine.ARMS[1:],'previous')


def replay(rec, old, head, assets, *, debug=None):
    h,reader,fitted,native,saved,vocab,priors,state,heads=assets
    frame,_,_,local=rec
    original,past,turn=frame.original[0];key=original.key;k=prev.base.run.partition(key[0])
    q=tuple(old['q']);alpha=vocab.get(q[1],{()})
    assert old['n']==len(alpha)
    if not original.links:
        return dict(counts={t:old['counts']['candidate'] for t in VARIANTS},changes={},examples=[])
    field,old_heads,_=prev.old.menu.proposals(frame,q,local,*saved[k][:2],alpha)
    spec=model.questions(frame,local).get(q)
    opts,_=model.probe(rec,spec,priors,heads[head],alpha)
    fresh,_=prev.snapshot.mem.new_frame(frame,q,local,fitted,h)
    (pub,_,_),addr,prep,*_=fresh.original
    assert addr==q
    ids=prep[1][2];locked=prep[2][True][1];temperature=h[3].temperature
    starts=np.array([ids.index(f) for f in locked]);links=np.arange(len(locked))
    before=[softmax(prev.base.ENGINE.binding.source_table(prep[1],r)/temperature,axis=1) for r in (True,False)]
    compiled=prev.base.ENGINE.compile_one(pub,h[0],h[1],h[3],h[4],h[5],.30,trip=True,prepared=prep,address=q)
    sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    emb=h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    vs=study.design.public_support(field,alpha,spec)
    cols=np.array([field.column(v) for v in vs]);widths=np.bincount(cols,minlength=len(field.values))
    weight=.75*field.background[cols]/widths[cols]+.25*np.array([int(v in alpha)/len(alpha) for v in vs])
    np.testing.assert_allclose(weight.sum(),1.,atol=2e-12)
    known={v for f in pub.frames for v in [pub.bank[f].get(q[1],())]}
    def signature(v):
        return (compiled[1](v),v if v in known else None,tuple(s.test.hit(v) for s in sensors),field.column(v),
                spec.column(v) if spec else None)
    groups=defaultdict(list)
    for j,v in enumerate(vs):groups[signature(v)].append(j)
    def raw_at(v):
        raw,_=prev.base.exp.amend(pub,q,v,compiled[2](v),prep,fresh.ordering[1],sensors,h)
        for rows in (enumerate(old_heads),opts.items()):
            for i,b in rows:
                if b.delta[b.field.column(v)]>.25:
                    raw=prev.base.replace_switch(pub,q,v,prep,raw,b,i,h)
        return raw
    def probs(raw):
        return [softmax(prev.base.ENGINE.binding.source_table(raw[2],r)/temperature,axis=1) for r in (True,False)]
    neutral=[np.zeros_like(b) for b in before]; compiled_groups={}
    for sig,jj in groups.items():
        indices=np.asarray(jj);v=vs[jj[0]];raw=raw_at(v);posterior=probs(raw)
        compiled_groups[sig]=(v,raw,posterior)
        for a in range(2):neutral[a]+=weight[indices].sum()*posterior[a]
    for p in neutral:np.testing.assert_allclose(p.sum(axis=1),1.,atol=2e-12)
    # Factual value and answer enter only after the no-read margin is fixed.
    clean=prev.base.run.base.prev.native.read_log(past,q);truth=prev.base.run.base.prev.native.target(turn,pub)
    counted=defaultdict(list)
    for v in sorted(alpha|{clean}):counted[signature(v)].append(v)
    totals={v:np.array(old['counts']['candidate']) for v in VARIANTS};changes=Counter();examples=[]
    for sig,values in counted.items():
        sample=clean if clean in values else values[0]
        if sig in compiled_groups and compiled_groups[sig][0]==sample:
            _,raw,posterior=compiled_groups[sig]
        else:
            raw=raw_at(sample);posterior=probs(raw)
            if sig in compiled_groups:
                np.testing.assert_allclose(posterior,compiled_groups[sig][2],atol=1e-11)
        ok=[];margins=[];winners=[]
        for a in range(2):
            p=posterior[a];wins=p.argmax(axis=1);gap=p[links,wins]-p[links,starts]
            changes_since=(before[a][links,wins]-before[a][links,starts]<=.25)&(neutral[a][links,wins]-neutral[a][links,starts]<=.25)
            ok.append((wins!=0)&(wins!=starts)&(gap>.25)&changes_since)
            margins.append(gap);winners.append(wins)
        same=ok[0]&ok[1]&(winners[0]==winners[1])
        directions=[(same,winners[0],np.minimum(*margins)),(ok[0],winners[0],margins[0]),(ok[1],winners[1],margins[1])]
        if not any(a.any() for a,_,_ in directions):continue
        # Preserve the existing proposal and its order when the link already
        # has licensed evidence; the new rule only fills a gap in the menu.
        occupied={a.link for a,v in raw[3] if v>.25}
        entries=[]
        for valid,wins,gap in directions:
            entries.append(tuple((int(i),int(ids[wins[i]]),float(gap[i])) for i in np.flatnonzero(valid) if i not in occupied))
        if not any(entries):continue
        base=prev.identity.binary.decoded(pub,q,sample,raw,fresh,h,reader,emb,state)
        def apply(raw,v,rows):
            new=[(prev.base.ENGINE.Alternative(i,f,locked[i],q,tuple(v),1.,{}),g) for i,f,g in rows]
            adjusted=(*raw[:3],[*raw[3],*new])
            return prev.identity.binary.decoded(pub,q,v,adjusted,fresh,h,reader,emb,state)['candidate']
        # New proposals are rare. Replay all their concrete reports exactly,
        # including a separate check of both margins on every active branch.
        for v in values:
            if v==sample:
                actual_raw=raw;original_plan=base['candidate']
            else:
                actual_raw=raw_at(v)
                np.testing.assert_allclose(posterior,probs(actual_raw),atol=1e-11)
                assert occupied=={a.link for a,margin in actual_raw[3] if margin>.25}
                original_plan=prev.identity.binary.decoded(pub,q,v,actual_raw,fresh,h,reader,emb,state)['candidate']
            prev_pair,_,before_refs=prev.audit.count(original_plan,q,v,truth)
            if v==clean:
                assert prev_pair==old['counts']['candidate'][0]
            memo={}
            for variant,proposal in zip(VARIANTS,entries,strict=True):
                if not proposal:continue
                if proposal not in memo:
                    memo[proposal]=prev.audit.count(apply(actual_raw,v,proposal),q,v,truth)
                pair,_,after=memo[proposal]
                delta=np.subtract(pair,prev_pair)
                totals[variant]+=np.outer([v==clean,v in alpha],delta)
                changes[variant+'_reports']+=1
                if v==clean:
                    changes[variant+'_factual_licensed']+=len(proposal)
                    for y,lft,rgt in zip(truth[1],before_refs,after,strict=True):
                        if not y or lft==rgt:continue
                        changes[variant+'_helped']+=int(rgt==y);changes[variant+'_harmed']+=int(lft==y)
                    examples.append(dict(variant=variant,proposal=proposal,before=list(before_refs),after=list(after),
                                         truth=list(truth[1]),state_delta=int(delta[0])))
    return dict(counts={t:x.tolist() for t,x in totals.items()},changes=changes,examples=examples)


def main():
    parser=ArgumentParser(description=__doc__)
    for x in ('inputs','archive','weights','cache'):parser.add_argument('--'+x,required=True,type=Path)
    args=parser.parse_args();roster=engine.run.ranking.check_inputs(args)
    protocol=dict(code=sha(__file__),parent=sha(study.PARENT/'scores.json'),oracle=sha(oracle.ROOT/'scores.json'),
        method='Use the registered fallback in all arms. Keep the original closed decoder and shared posterior tables. Where a source has no previously licensed proposal, consider the MAP source in the shared local table. Require a non-null change, a post-read gap above 0.25, and both pre-read and mean no-observation margins at or below 0.25 for this same pair. Compute the no-observation margin from public hypothetical responses to the same address before revealing its value. The primary arm requires both raw and rule-adjusted tables to license the same edit. Apply native consistency and state protection afterward. Both baselines keep their original shared inputs and outputs. Single-table variants diagnose the consensus requirement. No head is refit.',
        thresholds=prev.read(study.PARENT/'protocol.json')['thresholds'],family=FAMILY,draws=500000)
    if not (ROOT/'protocol.json').exists():atomic_json(ROOT/'protocol.json',protocol)
    assert prev.read(ROOT/'protocol.json')==protocol
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    original=prev.read(study.PARENT/'rows.json')
    for k in range(3):
        part=ROOT/f'fold-{k}.json'
        if part.exists():continue
        rows=[]
        for rec,r,key in zip(prev.audit.records(args.inputs),original,roster,strict=True):
            assert list(rec[0].original[0][0].key)==r['key']==key
            if prev.base.run.partition(key[0])!=k:continue
            o=r['chosen'];x=replay(rec,o,(k+1)%3,assets)
            rows.append(dict(key=key,labels=r['labels'],q=o['q'],n=o['n'],**x))
        atomic_json(part,rows);print('Tested shared-score admission on fold',k,flush=True)
    combined={tuple(r['key']):r for k in range(3) for r in prev.read(ROOT/f'fold-{k}.json')}
    units=[];panels=defaultdict(list);diag=Counter()
    for old in original:
        r=combined[tuple(old['key'])];o=old['chosen'];n=r['n']
        assert r['q']==o['q'] and n==o['n']
        diag.update(r['changes']);units.append(dict(key=[(r['key'][0],)],endpoints=r['labels']))
        for variant in VARIANTS:
            data=[r['counts'][variant],*[o['counts'][b] for b in engine.ARMS[1:]],o['counts']['candidate']]
            panels[variant].append([engine.point(cell,n) for cell in data])
    reports={v:prev.audit.stats.comparisons(units,np.asarray(p,dtype=float),dict(metrics=['state','copy_source'],controls=list(CONTROLS)),FAMILY)
             for v,p in panels.items()}
    atomic_json(ROOT/'scores.json',dict(variants=reports,diagnostic=diag,protocol=sha(ROOT/'protocol.json'),
                                        parts=[sha(ROOT/f'fold-{k}.json') for k in range(3)]))


if __name__=='__main__':
    main()
