"""Cross-fit source evidence from concrete historical field values on the original fitting roster."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_public_agreement as binary

audit, base, pair = binary.audit, binary.base, binary.pair
PARENT = Path('benchmarks/results/edit_closure_frames_read_attribution_20261207')
ROOT = PARENT.with_name('edit_closure_frames_report_identity_20261207')


@dataclass
class Field:
    values: tuple
    index: dict
    guess: int
    background: np.ndarray
    noise: np.ndarray

    def column(self, v):
        return self.index.get(v, self.index[None])


def field_values(pub, q, local, imputer, alphabet):
    values, design = audit.memory.candidate(pub, q, *local)
    probabilities = np.asarray(imputer.probabilities(design), dtype=float)
    assert values[-1] is None and len(set(values)) == len(values)
    best = int(probabilities.argmax())
    guess = best if values[best] is not None and probabilities[best] - probabilities[0] > .02 else 0
    slot = q[1]
    public = {b.get(slot, ()) for b in pub.bank.values()}
    public.update((pub.mentions.get(slot, ()), pub.recent.get(slot, ()), pub.current.get(slot, ())))
    for link in pub.links:
        public.add(tuple(link.cues.get(slot, ())))
    extra = sorted(public.difference(values))
    space = tuple([*values[:-1], *extra, None])
    idx = {v:k for k,v in enumerate(space)}
    bg = np.r_[probabilities[:-1], np.full(1+len(extra), probabilities[-1]/(1+len(extra)))]
    noise = np.array([int(v in alphabet) for v in space], dtype=float)
    noise[-1] = len(alphabet) - int(noise[:-1].sum())
    assert noise[-1]>=0 and len(alphabet)
    return Field(space, idx, guess, bg, noise / len(alphabet))


def source_design(frame, q, local, field):
    pub = frame.original[0][0]
    ids, starts = list(frame.original[2][1][2]), frame.original[2][2][True][1]
    owner, slot = q
    n, m = len(ids), len(field.values)
    resident = np.zeros((n,m))
    latest = np.zeros_like(resident)
    seen = np.zeros_like(resident)
    for row, f in enumerate(ids):
        if f:
            resident[row,field.column(pub.bank[f].get(slot,()))] = 1.
        for e in local[0].get(slot, ()):
            if f and e.destination==f:
                pos = field.column(e.value)
                seen[row,pos] = 1.
                latest[row,:] = 0.
                latest[row,pos] = 1.
    named = np.array([v is not None and bool(v) for v in field.values])
    public = np.stack([np.arange(m)==field.guess, named, np.arange(m)==field.index[None],
                       resident[ids.index(owner)], np.log1p(20*field.background)/3,
                       np.log1p(20*field.noise)/3],axis=1)
    owned = np.array([f==owner for f in ids])
    parent = np.array([bool(f and (local[1].get(f)==owner or local[1].get(owner)==f)) for f in ids])
    rare = 1./np.maximum(1,resident[1:].sum(axis=0))
    for link,start in zip(pub.links,starts,strict=True):
        cue = set(link.cues.get(slot, ()))
        match = np.array([bool(v and cue.intersection(v)) for v in field.values])
        features = np.column_stack([public,match])
        common = np.broadcast_to(features,(n,*features.shape))
        own_evidence = np.stack([resident, resident*rare, resident*named, resident*match,
                                 latest, seen, latest*match, seen*rare],axis=-1)
        start_mask = np.array([f==start for f in ids])
        role = np.column_stack([owned,start_mask,parent,[f==0 for f in ids],
                               [pub.similarity.get(f,0.) for f in ids]])
        joint = (role[:,None,:,None]*features[None,:,None,:]).reshape(n,m,-1)
        context = np.concatenate([common, own_evidence, joint],axis=-1)
        extra = [own_evidence*(link.action==kind) for kind in ('switch_frame','request_compare')]
        yield np.concatenate([context,*extra],axis=-1)


def fit(examples, estim, vocab):
    samples = []
    for frame,q,_,local in examples:
        pub,past,turn = frame.original[0]
        field = field_values(pub,q,local,estim,vocab.get(q[1],{()}))
        ids = list(frame.original[2][1][2])
        labels = base.run.base.prev.native.target(turn,pub)[1]
        actual = field.column(base.run.base.prev.native.read_log(past,q))
        for x,p,y in zip(source_design(frame,q,local,field),frame.ordering[1],labels,strict=True):
            samples.append((x,field.background,p,field.noise,ids.index(y),actual,1/len(labels)))
    return pair.train(samples)


def collapse(clean, prior, guess):
    keep = np.arange(clean.shape[1])!=guess
    pooled = clean.copy()
    if keep.any():
        marginal = prior @ clean[:,keep]
        pooled[:,keep] = clean[:,keep].sum(axis=1)[:,None] * (marginal/marginal.sum())
    np.testing.assert_allclose(pooled.sum(axis=1),1.,atol=1.e-12)
    np.testing.assert_allclose(prior @ pooled, prior @ clean,atol=1.e-12)
    return pooled


def probes(frame,q,local,estim,coef,alphabet):
    pub = frame.original[0][0]
    ids,starts = list(frame.original[2][1][2]),frame.original[2][2][True][1]
    field = field_values(pub,q,local,estim,alphabet)
    options = {'full':[], 'pooled':[]}
    for x,p,start in zip(source_design(frame,q,local,field),frame.ordering[1],starts,strict=True):
        clean = pair.predict(x,field.background,coef)
        for arm,law in [('full',clean),('pooled',collapse(clean,p,field.guess))]:
            joint = (.75*law+.25*field.noise).T*p
            mass = joint.sum(axis=1)
            post = joint/mass[:,None]
            np.testing.assert_allclose(mass@post,p,atol=1.e-12)
            moves = [base.exp.field.move(p,row,ids.index(start)) for row in post]
            options[arm].append(binary.Probe(field,ids,post,[ids[idx] for idx,_ in moves],
                                             np.array([delta for _,delta in moves])))
    return field,options


def replay(record, old, heads, fitted, reader, state_head, estim, coef, vocab):
    frame,q,sensors,local = record
    pub,past,turn = frame.original[0]
    assert tuple(old['key'])==pub.key and tuple(old['q'])==q
    original_counts = {a:np.array([old['branches'][a]['actual'],old['branches'][a]['uniform']]) for a in audit.ARMS}
    counts = {mode:{a:b.copy() for a,b in original_counts.items()} for mode in ('full','pooled')}
    diag = defaultdict(float)
    if pub.links:
        truth = base.run.base.prev.native.target(turn,pub)
        alphabet = vocab.get(q[1],{()})
        actual = base.run.base.prev.native.read_log(past,q)
        field, options = probes(frame,q,local,estim,coef,alphabet)
        idx = field.column(actual)
        prob = .25*field.noise.copy()
        prob[idx] += .75
        starts = frame.original[2][2][True][1]
        diag['public_disagrees'] = idx!=field.guess
        active = defaultdict(dict)
        for mode,items in options.items():
            for i,(b,y,start) in enumerate(zip(items,truth[1],starts,strict=True)):
                if y:
                    diag[mode+'_log_loss'] -= prob @ np.log(np.maximum(1e-300,b.posterior[:,b.ids.index(y)]))
                    diag[mode+'_factual_proposals'] += int(b.delta[idx]>.25)
                    diag[mode+'_correct_proposals'] += int(b.delta[idx]>.25 and b.predicted[idx]==y and start!=y)
                    diag[mode+'_harmful_proposals'] += int(b.delta[idx]>.25 and b.predicted[idx]!=y and start==y)
                for k in np.flatnonzero(b.delta>.25):
                    active[k].setdefault(mode,[]).append(i)
        branches = [v for v in sorted(alphabet | {actual}) if field.column(v) in active]
        diag['active_frame'] = bool(branches)
        if branches:
            fresh,_ = binary.snapshot.mem.new_frame(frame,q,local,fitted,heads)
            (pub,_,_),_,prep,*_ = fresh.original
            compiled = base.ENGINE.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],
                                               .30,trip=True,prepared=prep,address=q)
            embed = heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
            for v in branches:
                raw,_ = base.exp.amend(pub,q,v,compiled[2](v),prep,fresh.ordering[1],sensors,heads)
                original = binary.decoded(pub,q,v,raw,fresh,heads,reader,embed,state_head)
                for mode,indices in active[field.column(v)].items():
                    revised = raw
                    for i in indices:
                        revised = base.replace_switch(pub,q,v,prep,revised,options[mode][i],i,heads)
                    after = binary.decoded(pub,q,v,revised,fresh,heads,reader,embed,state_head)
                    for a,plan in after.items():
                        before,_,refs = audit.count(original[a],q,v,truth)
                        end,_,new_refs = audit.count(plan,q,v,truth)
                        if v==actual:
                            assert before==old['branches'][a]['actual']
                            if a=='candidate':
                                for y,u,w in zip(truth[1],refs,new_refs,strict=True):
                                    if y and w!=u:
                                        diag[mode+'_helped'] += int(w==y)
                                        diag[mode+'_harmed'] += int(u==y)
                        counts[mode][a] += np.outer([v==actual,v in alphabet], np.subtract(end,before))
    return dict(key=pub.key, fold=old['fold'], q=q, labels=old['labels'], alphabet=old['alphabet'],
                counts={k:{a:v.tolist() for a,v in arms.items()} for k,arms in counts.items()},
                diagnostics={k:float(v) for k,v in diag.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ('archive','cache','weights','inputs'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args = parser.parse_args()
    read = lambda p:json.loads(p.read_text())
    lock = read(ROOT/'protocol.json')
    prior = read(PARENT/'protocol.json')
    assert prior['thresholds']==lock['thresholds']
    assert (sha(args.inputs),sha(args.archive),sha(args.cache/'dstc9-250.npz'))==(prior['inputs'],prior['archive'],prior['reader'])
    assert sha(PARENT/'rows.json')==read(PARENT/'scores.json')['rows']
    heads,split,reader,_,fitted = audit.training.inputs(args)
    blob = base.old.PARENT/'snapshot-head.joblib'
    assert sha(blob)==prior['states']
    state_head = joblib.load(blob)
    vocabulary = {s:set(v) for s,v in heads[0][-1].items()}
    estim = audit.fit_memory(args.inputs,split['roster']['rank_fit'])
    examples = [r for r in audit.records(args.inputs) if r[0].original[0][0].links]
    channels = {}
    for k in range(3):
        training = [r for r in examples if base.run.partition(r[0].original[0][0].key[0])!=k]
        channels[k] = fit(training,estim[k],vocabulary)
        print('Fitted dialogue rotation',k,flush=True)
    del examples, training
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:
        joblib.dump(channels,f)
    parents = read(PARENT/'rows.json')
    rows = []
    for r,old in zip(audit.records(args.inputs),parents,strict=True):
        k = base.run.partition(r[0].original[0][0].key[0])
        assert k==old['fold']
        rows.append(replay(r,old,heads,fitted,reader,state_head,estim[k],channels[k],vocabulary))
    assert [list(r['key']) for r in rows]==split['roster']['rank_fit']
    atomic_json(ROOT/'rows.json',rows)
    controls = [*audit.ARMS[1:],'parent','pooled_response']
    values,units = [],[]
    for r,old in zip(rows,parents,strict=True):
        b = old['branches']['candidate']
        fields = [r['counts']['full'][a] for a in audit.ARMS] + [[b['actual'],b['uniform']],r['counts']['pooled']['candidate']]
        values.append([.75*np.array(f)+.25*np.array(u)/r['alphabet'] for f,u in fields])
        units.append(dict(key=[(r['key'][0],)],endpoints=r['labels']))
    report = audit.stats.comparisons(units,np.asarray(values),dict(metrics=['state','copy_source'],controls=controls),lock['family'])
    diagnostics = Counter()
    for r in rows:
        diagnostics.update(r['diagnostics'])
    atomic_json(ROOT/'scores.json',dict(runner=sha(__file__),rows=sha(ROOT/'rows.json'),protocol=sha(ROOT/'protocol.json'),
                heads=sha(ROOT/'heads.joblib'),comparisons=report,diagnostics=dict(diagnostics)))
    print('Completed',len(rows),'training frames',flush=True)


if __name__=='__main__':
    main()
