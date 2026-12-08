"""Fit a coherent source/field association and diagnose the one-read margin on rank_fit."""
from collections import Counter
from itertools import combinations

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_switch_channel as base
from . import edit_closure_frames_balanced_channel as model

PARENT = base.PARENT.parent/'edit_closure_frames_transfer_evidence_20261206'
PARTS = (0,1,2)


def inputs(args):
    h, split, rank, items = base.mem.environment(args)
    imputer, matched = joblib.load(base.snap.PARENT/'imputer-and-control.joblib')
    return (matched,*h[1:]), split, rank, items, imputer


def build(items, h, imputer, index, schedule):
    cases, stats = [], [[],[],[]]
    for frame, anchor, _, local in items('rank_fit'):
        pub, past, turn = frame.original[0]
        if not any(l.action=='switch_frame' for l in pub.links):
            continue
        fresh,_ = base.mem.new_frame(frame, anchor, local, imputer, h)
        case = base.prepare(frame, fresh, local, imputer, h, index)
        q = schedule.get(pub.key,anchor)
        assert q in pub.menu
        label = base.run.base.prev.native.target(turn,pub)
        real = base.run.base.prev.native.read_log(past,q)
        k = base.run.partition(pub.key[0])
        example = base.Example(fresh,case,anchor,q,label,real,k)
        design = model.design(case,q,fresh.original[0][0],local)
        _,ids,pos,p,_,fields,hist = case
        stats[k].append(model.fit_statistics(design,p,hist[q],ids.index(label[1][pos]),fields[q[1]].column(real)))
        cases.append((example,local))
    return cases,stats


def evaluate(e, local, heads, h):
    pub, ids, i, p, inc, fields, history = e.case
    truth = e.label[1][i]
    target, incumbent = ids.index(truth),ids.index(inc)
    k = e.part
    relevant = {t:{} for t in heads if k not in t}
    public = {}
    bound = {}
    net = {t:{} for t in relevant}
    past = e.frame.original[0][1]
    raw_by_head = {}
    for q in pub.menu:
        fi = fields[q[1]]
        obs = base.run.base.prev.native.read_log(past,q)
        j = fi.column(obs)
        if target != incumbent:
            b = model.gap_upper(p,history[q],fi.noise,target,incumbent)
            bound[q] = float(b[j])
        x = model.design(e.case,q,e.frame.original[0][0],local)
        public[q] = (float(history[q][j]), len(fi.values))
        for t,options in relevant.items():
            b = model.probe(e.case,q,x,heads[t])
            options[q] = b
            net[t][q] = base.exact_net(e,q,b,h)
            if len(t)==2:
                pred = int(b.predicted[j])
                raw_by_head[q] = pred
                if bound:
                    assert b.posterior[j,target]-b.posterior[j,incumbent] <= bound[q]+1e-9
    assert truth != 0
    part_results = {t:(k,pub.key,e.anchor,base.route_features(opts,e.anchor),net[t]) for t,opts in relevant.items()}
    # Independent of every fitted association. These flags use the factual field class, with
    # its posterior still computed under the original 25% observation noise.
    opposite = p[target]-p[incumbent]
    diag = {'key':pub.key,'fold':k,'source':truth,'incumbent':inc,'sample':e.sample,'anchor':e.anchor,
            'initial_correct':inc==truth,'pure':base.ENGINE.switch.pure_switch(pub),'true_prior':float(p[target]),
            'incumbent_prior':float(p[incumbent]),'already_above':bool(opposite>.25),'addresses':len(pub.menu),
            'upper_at_anchor':bound.get(e.anchor), 'best_upper':max(bound.values()) if bound else None,
            'public_field_mass_at_anchor':public[e.anchor][0],
            'learned_factual_source_at_anchor':raw_by_head[e.anchor],
            'best_factual_source_possible':truth!=inc and truth in raw_by_head.values()}
    return part_results,diag


def main():
    args = base.arguments()
    h, split, _, items, imp = inputs(args)
    upstream = base.run.base.prev.read_json(PARENT/'training.json')
    schedule = {tuple(row['key']):tuple(row['fit_read']) for row in upstream['schedule']}
    cases, stats = build(items,h,imp,base.exp.field.lexicon(h[0][-1]),schedule)
    assert all(e.case[0].key[0] in split['dialogues']['rank_fit'] for e,_ in cases)
    print('One-field fitting cases',len(cases),flush=True)
    heads = {t:model.fit([s for k in t for s in stats[k]]) for n in (1,2,3) for t in combinations(PARTS,n)}
    held = {t:[] for t in heads}
    diagnostics = []
    for n,(e,local) in enumerate(cases):
        group,diag = evaluate(e,local,heads,h)
        for t,row in group.items(): held[t].append(row)
        diagnostics.append(diag)
        if (n+1)%200==0: print('Cross-fitted switches',n+1,flush=True)
    records = []
    train = []
    for k in PARTS:
        outer = tuple(j for j in PARTS if j!=k)
        inner = [row for j in outer for row in held[(j,)] if row[0] in outer]
        assert len({r[1] for r in inner})==len(inner)
        router = base.fit_route(inner)
        for row in held[outer]:
            part,key,a,x,v = row
            assert part==k
            train.append(row)
            q,pred = base.choose(router,x,a)
            records.append({'key':key,'fold':k,'anchor':a,'selected':q,'forecast':pred,'net':v[q],
                            'original_net':v[a],'best_net':max(v.values()),'worst_net':min(v.values())})
    router = base.fit_route(train)
    blob = args.output/'source-and-router.joblib'
    with atomic_binary(blob,replace=False) as out: joblib.dump((heads[PARTS],router),out,compress=3)
    error = [d for d in diagnostics if not d['initial_correct']]
    counts = Counter(frames=len(cases), wrong=len(error), candidate_already_above=sum(d['already_above'] for d in error),
                     factual_possible_at_anchor=sum(not d['already_above'] and d['upper_at_anchor']>.25 for d in error),
                     factual_possible_anywhere=sum(not d['already_above'] and d['best_upper']>.25 for d in error),
                     learned_factual_at_anchor=sum(d['learned_factual_source_at_anchor']==d['source'] for d in error),
                     learned_factual_anywhere=sum(d['best_factual_source_possible'] for d in error))
    summary = {}
    for k in (*PARTS,'all'):
        rr = [r for r in records if r['fold']==k or k=='all']
        summary[str(k)] = {'frames':len(rr),'changed_address':sum(r['selected']!=r['anchor'] for r in rr),
                  'corrections':sum(max(0,r['net']) for r in rr),'harms':sum(max(0,-r['net']) for r in rr),
                  'best_net':sum(r['best_net'] for r in rr),'original_net':sum(r['original_net'] for r in rr),
                  'oracle_supported_dialogues':len({r['key'][0] for r in rr if r['best_net']>0}),
                  'highest_forecast':max(r['forecast'] for r in rr)}
    atomic_json(args.output/'training.json',{'runner':sha(__file__),'model':sha(model.__file__),
                'parent':sha(PARENT/'evaluation-lock.json'),'source_head':sha(blob),'archive':sha(args.archive),
                'reader_features':sha(args.cache/'dstc9-250.npz'),'train_dialogues':len(split['dialogues']['rank_fit']),
                'source_margin':.25,'address_margin':.30,'state_margin':.02,'replacement':.25,
                'counts':dict(counts),'results':summary,'diagnostic':diagnostics,'routing':records})
    print(dict(counts),summary,flush=True)


if __name__=='__main__':
    main()
