"""Training-only test of adding a public historical snapshot plus visible writes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer

from experiments.io import atomic_json
from . import benchmark_edit_closure_frames_joint_read as run


def state_response(public,q,value,compiled,heads):
    _,_,branch,_,prior,_ = compiled
    _,options,post,eligible = branch(value)
    fixed,proposal,modest = options[True]
    refs = run.engine.admit(public,fixed[1],eligible,.25)
    def gain(plan):
        x = run.engine.decode.confidence_features(public,q,value,fixed,plan,prior,post)
        return heads[2].deltas.predict(heads[2].vectorizer.transform([x]))[0][0]
    state = modest if gain((modest,fixed[1]))>.02 else fixed[0]
    if refs != fixed[1] and run.engine.switch.pure_switch(public):
        snap = run.engine.witness.hold_snapshot(public,post,proposal[0],refs,True)
        if snap != fixed[0] and gain((snap,refs))<=.02:
            refs = fixed[1]
        else:
            state = snap
    return state,refs


def proposals(public,q,response,base,refs):
    n = run.prev.native
    pure = run.engine.switch.pure_switch(public)
    frames = refs if pure else (*refs,n.majority_anchor(public),public.frames[-1],q[0])
    for f in dict.fromkeys(frames):
        if not f:
            continue
        pool = {s:run.engine.models.Choice('refer',f,v) for s,v in public.bank[f].items() if v}
        if q[0]==f:
            pool[q[1]] = run.engine.models.Choice('inform',f,response)
        pool.update({s:run.engine.models.Choice('span',0,v) for s,v in public.current.items() if v})
        old = {s:c.value for s,c in base.items() if c.value}
        for keep in (False,True):
            plan = {**base,**pool} if keep else pool
            vals = {s:c.value for s,c in plan.items() if c.value}
            if vals==old:
                continue
            changes = {s for s in old.keys()|vals.keys() if old.get(s)!=vals.get(s)}
            x = {'overlay':keep,'frame_is_read':f==q[0],'frame_is_ref':f in refs,'pure':pure,
                 'frame_is_latest':f==public.frames[-1],'age':1/(public.key[1]-public.created[f]),
                 'mpnet_similarity':public.similarity.get(f,0.),'writes':len(public.current),'slots':len(vals),
                 'baseline_slots':len(old),'edits':len(changes),'links':len(refs),
                 'agrees_on_report':response==public.bank[q[0]].get(q[1],()),
                 **{'change_'+s:1 for s in changes},**{'writing_'+s:1 for s in public.current}}
            yield plan,x


def cases_for(rows,heads,floor):
    records = []
    for public,history,turn in rows:
        compiled = run.engine.compile_one(public,heads[0],heads[1],heads[3],heads[4],heads[5],floor,trip=False)
        q = compiled[0]
        # This exploratory screen uses only the factual response.
        response = run.prev.native.read_log(history,q)
        state,refs = state_response(public,q,response,compiled,heads)
        truth,_ = run.prev.native.target(turn,public)
        def correct(plan):
            return int({s:c.value for s,c in plan.items() if c.value}==truth)
        base = correct(state)
        choices = [(x,correct(plan)-base) for plan,x in proposals(public,q,response,state,refs)]
        records.append((public.key,base,choices))
    return records


def main():
    p = ArgumentParser(description=__doc__)
    for name in ('archive','weights','cache','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    corpus,z,split,_ = run.prev.inputs(args)
    heads,freeze = run.load(args.output)
    report = {}
    for fold in ('rank_fit','gate_fit','select'):
        data = cases_for(run.prev.confidence.run_cases(corpus,z,split['roster'][fold],heads[0]),heads,freeze['read_floor'])
        if fold=='rank_fit':
            vec = DictVectorizer(sparse=False)
            examples = [(x,delta,1/len(opts)) for _,_,opts in data for x,delta in opts]
            x = vec.fit_transform([e[0] for e in examples])
            model = HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=30,
                    early_stopping=False,l2_regularization=4.,random_state=737)
            model.fit(x,[e[1] for e in examples],sample_weight=[e[2] for e in examples])
        counts = Counter()
        for _,base,opts in data:
            counts['base_hits']+=base
            counts['oracle_extra']+=max([0,*[delta for _,delta in opts]])
            if opts:
                estimates = model.predict(vec.transform([x for x,_ in opts]))
                i = int(np.argmax(estimates))
                if estimates[i]>.02:
                    counts['accepted']+=1
                    counts['corrections']+=int(opts[i][1]>0)
                    counts['regressions']+=int(opts[i][1]<0)
        report[fold] = {'frames':len(data),**counts}
        print(fold,report[fold],flush=True)
    atomic_json(args.output/'training-state-menu.json',{'noise':'factual clean only','source_changes':0,
                'scope':'training only, diagnostic, no holdout comparison','folds':report})


if __name__=='__main__':
    main()
