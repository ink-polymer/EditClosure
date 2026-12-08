"""Fit address decisions to the realized gain of the frozen shared-focus decoder."""

from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_shared_focus as shared


run = shared.run
SOURCE = shared.PARENT.parent / 'edit_closure_frames_shared_focus_20261206'
FAMILY = 1152


def alternatives(rec, designs, focus, policy, heads, turns):
    routed, _ = run.route(*rec, policy, 'all')
    chosen, ordering, _ = shared.prepare(rec,routed,designs,focus,heads,policy,turns)
    (pub, _, _), original, refreshed, *extra = chosen
    if not pub.links:
        return chosen, ordering, {original: chosen}
    _, qs = run.pointing.public_rows(pub, refreshed, turns)
    options = run.pointing.options(qs,ordering[1],refreshed[1][2])
    acts = run.pointing.actions(options,policy[1],True)
    pending = defaultdict(list)
    for a in routed[2][-1]:
        if a.incumbent == refreshed[2][True][1][a.link] and 'discourse_probs' not in a.features:
            pending[a.address].append(a)
    items = {original: chosen}
    for address in sorted((set(pending) | set(acts)) - {original}):
        if address not in pub.menu:
            raise ValueError('Address is not publicly available')
        base = *refreshed[:3], pending[address]
        prepared = run.pointing.attach(base,address,acts.get(address,[]))
        items[address] = chosen[0], address, prepared, *extra
    return chosen, ordering, items


def forecast(item, ordering, heads):
    (pub,_,_),q,prep,*_=item
    original=prep[2][True][1]
    proposals=list(prep[-1])
    features={'nominations':len(proposals),'query_field':q[1],'read_latest':q[0]==pub.frames[-1],
              'public_similarity':pub.similarity.get(q[0],0.),'links':len(pub.links),
              'pure_switch':run.base.engine.switch.pure_switch(pub),'plug_in':0.}
    if not proposals:
        return features
    probe=heads[4]
    gains=list(zip(proposals,run.base.engine.gains(probe,proposals),strict=True))
    links=defaultdict(float)
    for signature in dict.fromkeys(a.signature for a in proposals):
        active=[(a,g) for a,g in gains if set(a.signature)&set(signature)]
        res=probe.report_gate.rescore(pub,signature,active,proposals)
        moved=run.base.engine.admit(pub,original,res,.25)
        refs,_=shared.paired_exchange.exchange(pub,prep[1][2],*ordering,original,moved,res)
        for a,g in res:
            features['peak_margin']=max(features.get('peak_margin',-1.),float(g))
            if refs[a.link] != original[a.link] and g>.25:
                amount=a.match_probability*g
                links[a.link]=max(links[a.link],amount)
                features['maximum_match']=max(features.get('maximum_match',0.),a.match_probability)
                features['legal_exchange']=refs!=moved or features.get('legal_exchange',False)
    features['plug_in']=float(sum(links.values()))
    features['verified_links']=len(links)
    return features


def covariates(address, old_address, x, anchor):
    vals={**x,'same_field':address[1]==old_address[1],'same_frame':address[0]==old_address[0],
          'old_field':old_address[1],'anchor_gain':anchor['plug_in'],
          'advantage':x['plug_in']-anchor['plug_in'],'old_nominations':anchor['nominations']}
    return vals


def source_hits(item, ordering, heads):
    (pub,past,turn),q,prep,*_=item
    labels=run.base.prev.native.target(turn,pub)[1]
    fixed=prep[2][True][1]
    def hits(refs):
        return sum(bool(y) and y==f for y,f in zip(labels,refs,strict=True))
    if not prep[-1]:
        return Fraction(hits(fixed))
    compiled,_=run.plans.compile_inputs(item,heads)
    alpha=set(heads[0][-1].get(q[1],((),)))
    clean=run.base.prev.native.read_log(past,q)
    known={pub.bank[f].get(q[1],()) for f in pub.frames}
    result=Fraction()
    for group in run.base.engine.decode.letter_groups(alpha,clean,lambda v:v if v in known else compiled[1](v)):
        response=min(group)
        raw=compiled[2](response)
        refs=fixed
        if raw[3]:
            _,refs=run.plans.rank.incumbent(pub,q,response,raw,prep[1],raw[3],heads[2],True)
            refs,_=shared.paired_exchange.exchange(pub,prep[1][2],*ordering,fixed,refs,raw[3])
        result+=hits(refs)*(Fraction(3*int(clean in group),4)+Fraction(len(group & alpha),4*len(alpha)))
    return result


def fit(training, corpus, heads, policy):
    blocks=[[] for _ in range(3)]
    for rec, ds in training:
        pub,_,turn=rec[0][0]
        f=run.partition(pub.key[0])
        ids=rec[0][2][1][2]
        ys=run.base.prev.native.target(turn,pub)[1]
        blocks[f].extend((x,ids.index(y)) for x,y in zip(ds['focus'],ys,strict=True))
    held=[run.pointing.discourse.fit_ranker([r for g,rs in enumerate(blocks) if g!=f for r in rs]) for f in range(3)]
    rows=[]
    oracle=Fraction()
    oracle_ids=set()
    for rec,design in training:
        pub=rec[0][0][0]
        group=run.partition(pub.key[0])
        old,order,choices=alternatives(rec,design['focus'],held[group],policy,heads,corpus[pub.key[0]]['turns'])
        if len(choices)<2:
            continue
        anchor=source_hits(old,order,heads)
        start=forecast(old,order,heads)
        best=Fraction()
        for q,item in choices.items():
            if q==old[1]:
                continue
            y=source_hits(item,order,heads)-anchor
            x=covariates(q,old[1],forecast(item,order,heads),start)
            rows.append({'key':pub.key,'fold':group,'address':q,'original':old[1],'x':x,
                        'net':float(y),'exact_net':str(y),'weight':1/(len(choices)-1)})
            best=max(best,y)
        oracle+=best
        if best:
            oracle_ids.add(pub.key[0])
    def fit_rows(records):
        vec=DictVectorizer()
        inputs=vec.fit_transform([r['x'] for r in records])
        residuals=[r['net']-r['x']['advantage'] for r in records]
        weights=[r['weight'] for r in records]
        return vec,Ridge(alpha=4.,solver='lsqr').fit(inputs,residuals,sample_weight=weights)
    audit=Counter()
    for f in range(3):
        vec,model=fit_rows([r for r in rows if r['fold']!=f])
        tests=defaultdict(list)
        for row in rows:
            if row['fold']==f:
                tests[row['key']].append(row)
        for group in tests.values():
            estimate=model.predict(vec.transform([r['x'] for r in group]))+[r['x']['advantage'] for r in group]
            pos=int(estimate.argmax())
            if estimate[pos]>.30:
                audit['switched']+=1
                audit['actual_extra_source_hits']+=group[pos]['net']
                audit['positive' if group[pos]['net']>0 else 'negative' if group[pos]['net']<0 else 'tied']+=1
    receipt={'label_rows':len(rows),'positive':sum(r['net']>0 for r in rows),
             'negative':sum(r['net']<0 for r in rows),'tied':sum(r['net']==0 for r in rows),
             'oracle_net_source_hits':str(oracle),'oracle_positive_dialogues':len(oracle_ids),
             'expected_multiple_options_frames':len({r['key'] for r in rows}),
             'inner_address_rank_crossfit':dict(audit),'crossfit_scope':'both new heads split by dialogue; upstream heads frozen'}
    return fit_rows(rows),rows,receipt


def choose(rec,ds,focus,policy,heads,turns,model):
    original,order,items=alternatives(rec,ds['focus'],focus,policy,heads,turns)
    old=original[1]
    qs=[q for q in items if q!=old]
    if not qs:
        return original,order,0,0.
    anchor=forecast(original,order,heads)
    xs=[covariates(q,old,forecast(items[q],order,heads),anchor) for q in qs]
    vec,ridge=model
    scores=ridge.predict(vec.transform(xs))+[x['advantage'] for x in xs]
    index=int(scores.argmax())
    return items[qs[index]] if scores[index]>.30 else original,order,len(qs),float(scores[index])


def main():
    args=run.plans.source.setup.arguments()
    lock=run.base.prev.read_json(SOURCE/'freeze.json')
    assert sha(shared.__file__)==lock['runner']
    heads,split,stream,rank=run.inputs(args)
    corpus,_,_,_=run.base.prev.inputs(args)
    p=shared.PARENT/'referring-heads.joblib'
    f=shared.PARENT/'focus-prior-heads.joblib'
    assert sha(p)==lock['address_policy'] and sha(f)==lock['public_prior']
    policy,_=joblib.load(p)
    focus=joblib.load(f)['focus']
    training=list(shared.stream_records(stream('rank_fit')))
    model,rows,receipt=fit(training,corpus,heads,policy)
    keys=[r[0][0][0][0].key for r in training]
    assert list(map(list,keys))==split['roster']['rank_fit']
    schedule=[choose(r,ds,focus,policy,heads,corpus[k[0]]['turns'],model)[0]
              for (r,ds),k in zip(training,keys,strict=True)]
    matched=run.plans.source.previous.refit_trippy(schedule,heads)
    del schedule,training
    blob=args.output/'route-and-matched.joblib'
    with atomic_binary(blob,replace=False) as out:
        joblib.dump((model,matched),out,compress=3)
    with atomic_binary(args.output/'out-of-fold-net-labels.json.gz',replace=False) as out:
        out.write(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
    atomic_json(args.output/'freeze.json',{'parent':sha(SOURCE/'freeze.json'),'runner':sha(__file__),
                'model':sha(blob),'label_digest':sha(args.output/'out-of-fold-net-labels.json.gz'),
                'fit':receipt,'train_frames':len(keys),'train_dialogues':len(split['dialogues']['rank_fit']),
                'state_margin':.02,'source_margin':.25,'read_floor':.30,'noise':.25,'reads':1,'family':FAMILY,
                'fit_folds':3,'randomization':'paired dialogue bootstrap, 500000 draws','evaluation':['gate_fit','select']})
    print('Frozen actual net labels:',receipt,flush=True)
    h=matched,*heads[1:]
    for fold in ('gate_fit','select'):
        old=run.plans.source.pairs(SOURCE,fold+'-focus-rows.json.gz')
        output=[]
        audits=Counter()
        for index,(rec,ds) in enumerate(shared.stream_records(stream(fold))):
            pub,past,_=rec[0][0]
            item,order,other,value=choose(rec,ds,focus,policy,heads,corpus[pub.key[0]]['turns'],model)
            q=item[1]
            switched=list(q)!=old[index]['address']
            audits['considered']+=bool(other)
            audits['changed']+=switched
            clean=run.base.prev.native.read_log(past,q)
            row=shared.measure(item,order,h,rank,clean)
            if switched or index%113==0:
                assert row==shared.measure(item,order,h,rank,clean,True)
                audits['verified_exhaustive']+=1
            if not switched:
                for k in ('candidate','fixed_plan','rules_on_independent','matched_marginal'):
                    assert row['outcomes'][k]==old[index]['outcomes'][k]
            row['address_trace']={'previous':old[index]['address'],'competing':other,'best_margin':value}
            output.append(row)
        score=run.base.prev.prior.scorer.score(output,{'roster':{'test':split['roster'][fold]},'family':FAMILY,
                                                       'bootstrap_draws':500000})
        score['stage']='training_partition_'+fold
        score.pop('factorial_prediction_change_frames')
        shared.exact_check(output,score)
        clusters=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in output]
        assert all(list(r['key'])==o['key'] and r['copy_labels']==o['copy_labels'] for r,o in zip(output,old,strict=True))
        values=np.array([[run.base.scores(r,'candidate'),run.base.scores(o,'candidate')] for r,o in zip(output,old,strict=True)])
        score['vs_previous_route']=run.base.prev.prior.scorer.stats.comparisons(clusters,values,
                              {'metrics':['state','copy_source'],'controls':['previous_route']},FAMILY)
        score['route']=dict(audits)
        run.base.prev.prior.dev.write_records(args.output/(fold+'-rows.json.gz'),output)
        atomic_json(args.output/(fold+'-scores.json'),score)
        print(fold,score['scores_percent']['candidate'],audits,flush=True)


if __name__=='__main__':
    main()
