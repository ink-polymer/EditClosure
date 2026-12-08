"""Fit acquisition on marginal source hits of the frozen learned gate."""

from argparse import ArgumentParser
from dataclasses import replace
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_report_gate as gate_run
from . import edit_closure_frames_joint_read as joint

prev = gate_run.prev
engine = gate_run.engine
ROOT = prev.prior.data.RESULTS/'edit_closure_frames_source_gate_20261206'
FAMILY = gate_run.FAMILY + 40


def anchor():
    lock = prev.read_json(ROOT/'freeze.json')
    for key, path in {'heads':ROOT/'heads.joblib','decoder':engine.__file__,'runner':gate_run.__file__,
                      'implementation':gate_run.model.__file__}.items():
        assert lock[key] == sha(path)
    assert (lock['source_gate'],lock['state_gate'],lock['read_floor']) == (.25,.02,.06)
    return joblib.load(ROOT/'heads.joblib'),lock


def scores(row,arm):
    clean,uniform = row['outcomes'][arm]
    return .75*np.asarray(clean)+.25*np.asarray(uniform)/row['alphabet']


def label(cases,heads,lock):
    a,s,_,ch,probe,m = heads
    examples, oracle = [],[]
    for case in cases:
        public = case[0]
        prep = engine.before(public,a,s,ch,m,include_disputed=probe.include_disputed)
        fallback,_,_,pending = prep
        candidates = list(zip(pending,engine.gains(probe,pending),strict=True))
        for c,g in candidates:
            assert joint.hypothetical(c,g,pending) == gate_run.model.features(public,c.signature,c,g,pending)
        bought,_,choices = joint.options(fallback,candidates,probe.acquisition,lock['read_floor'],probe.report_gate)
        margin = lock['source_gate']
        base,clean,dist = prev.evaluate_address(case,heads,lock['read_floor'],margin,prep,None)
        assert bought == base['address']
        orig = scores(base,'candidate')
        possible = [base]
        for q,x in choices.items():
            row,factual,distribution = prev.evaluate_address(case,heads,lock['read_floor'],margin,prep,q)
            possible.append(row)
            state_delta,src_delta = [float(new-old) for new,old in zip(prev.expected(row),prev.expected(base),strict=True)]
            examples.append({'key':public.key,'address':q,'features':x,'state_delta':state_delta,
                             'source_delta':src_delta,'same_factual_output':factual==clean,
                             'same_source_distribution':distribution==dist})
        # Each oracle endpoint is maximized separately. Every comparator in a
        # contrast still gets exactly the address selected for that contrast.
        delta = np.stack([scores(r,'candidate')-orig for r in possible])
        oracle.append({'key':public.key,'labels':base['copy_labels'],'anchor':bought,'extra':delta.max(axis=0).tolist(),
                       **{arm:np.max([scores(r,'candidate')-scores(r,arm) for r in possible],axis=0).tolist()
                          for arm in ('fixed_plan','rules_on_independent')}})
    return examples,oracle


def fit(args,corpus,vectors,split):
    heads,lock = anchor()
    folder = args.output
    examples,oracles,counts = {},{},{}
    for fold in ('rank_fit','gate_fit','select'):
        cases = list(prev.confidence.run_cases(corpus,vectors,split['roster'][fold],heads[0]))
        if fold=='rank_fit':
            train = cases
        rows,upper = label(cases,heads,lock)
        examples[fold],oracles[fold] = rows,upper
        denom = np.asarray([len(upper),sum(r['labels'] for r in upper)])
        counts[fold] = {**prev.counts(rows),'denominators':denom.tolist(),'oracle_pp':{
            k:(100*np.sum([r[k] for r in upper],axis=0)/denom).tolist()
            for k in ('extra','fixed_plan','rules_on_independent')}}
        print(fold,counts[fold],flush=True)
    with atomic_binary(folder/'training-labels.json.gz') as f:
        f.write(gzip.compress(json.dumps({'examples':examples,'oracles':oracles},separators=(',',':')).encode(),mtime=0))
    policies,trials = {},[]
    for weight in prev.WEIGHTS:
        for view in ('gate_aware','labels_only'):
            def project(row):
                return {k:v for k,v in row.items() if view=='gate_aware' or 'projected_' not in k}
            fit_rows = [{**r,'features':project(r['features'])} for r in examples['rank_fit']]
            regressor = prev.model.fit(fit_rows,None,lock['read_floor'],lock['source_gate'],weight)
            # DictVectorizer ignores omitted training columns during prediction.
            policy = joint.JointRead(heads[4].acquisition,lock['read_floor'],heads[4].report_gate,regressor)
            policies[weight,view] = policy
            folds = [dict(prev.candidate_results(examples[k],regressor)) for k in ('gate_fit','select')]
            for floor in prev.FLOORS:
                if floor >= lock['read_floor']:
                    trials.append({'weight':weight,'view':view,'floor':floor,'gate_fit':folds[0][floor],'select':folds[1][floor]})
    def order(t):
        src = [t[k]['additional_expected_source_hits'] for k in ('gate_fit','select')]
        state = [t[k]['additional_expected_state_hits'] for k in ('gate_fit','select')]
        return (min(src+state)>=-1e-10,min(src),sum(src),sum(state),t['floor'])
    best = max((t for t in trials if any(t[k]['read_changes'] for k in ('gate_fit','select'))),key=order)
    a,s,g,ch,probe,m = heads
    policy = policies[best['weight'],best['view']]
    probe = replace(probe,acquisition=policy)
    matched,trip = prev.prior.previous_run.fit_trip(train,a,s,ch,probe,m,best['floor'])
    with atomic_binary(folder/'heads.joblib',replace=False) as f:
        joblib.dump((matched,s,g,ch,probe,m),f,compress=3)
    atomic_json(folder/'freeze.json',{'heads':sha(folder/'heads.joblib'),'previous':sha(ROOT/'freeze.json'),
                'runner':sha(__file__),'implementation':sha(joint.__file__),'gate_code':sha(gate_run.model.__file__),
                'utility_code':sha(prev.model.__file__),'label_code':sha(prev.__file__),'decoder':sha(engine.__file__),
                'split':sha(prev.prior.lineage.PREVIOUS/'split.json'),'labels':sha(folder/'training-labels.json.gz'),
                'source_gate':.25,'state_gate':.02,'budget':1,'read_floor':best['floor'],'family':FAMILY,
                'selection':best,'trials':trials,'folds':counts,'trip':trip})
    print('frozen',best,flush=True)


def load(folder):
    lock = prev.read_json(folder/'freeze.json')
    for k,p in {'heads':folder/'heads.joblib','previous':ROOT/'freeze.json','runner':__file__,
                'implementation':joint.__file__,'gate_code':gate_run.model.__file__,'utility_code':prev.model.__file__,
                'label_code':prev.__file__,'decoder':engine.__file__,'split':prev.prior.lineage.PREVIOUS/'split.json'}.items():
        assert sha(p)==lock[k]
    return joblib.load(folder/'heads.joblib'),lock


def score(args,corpus,vectors,split,parent):
    folder,phase = args.output,args.action
    heads,lock = load(folder)
    keys = split['roster']['confirm'] if phase=='confirm' else parent['roster']['test']
    rows = prev.prior.previous_run.replay(prev.confidence.run_cases(corpus,vectors,keys,heads[0]),*heads,
                                         lock['read_floor'],(.25,))[.25]
    old = prev.read_pairs(ROOT,phase)
    scorer = prev.prior.scorer
    baseline = scorer.score(rows,{'roster':{'test':keys},'family':FAMILY,'bootstrap_draws':500000})
    baseline.pop('factorial_prediction_change_frames')
    assert [(tuple(r['key']),r['copy_labels']) for r in rows] == [(tuple(r['key']),r['copy_labels']) for r in old]
    values = np.stack((scorer.points(rows)[:,0],scorer.points(old)[:,0]),axis=1)
    clusters = [{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
    delta = scorer.stats.comparisons(clusters,values,{'metrics':['state','copy_source'],'controls':['old_selector']},FAMILY)
    baseline.update(prev.prior.previous_run.summarize(rows),against_previous=delta,freeze=sha(folder/'freeze.json'),
                    changed=sum(r['address']!=tuple(b['address']) for r,b in zip(rows,old,strict=True)))
    prev.prior.dev.write_records(folder/f'{phase}-paired.json.gz',rows)
    atomic_json(folder/f'{phase}-scores.json',baseline)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('fit','confirm','outer'))
    for name in ('archive','weights','cache','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    corpus,vectors,split,parent = prev.inputs(args,outer=args.action=='outer')
    if args.action=='fit':
        fit(args,corpus,vectors,split)
    else:
        score(args,corpus,vectors,split,parent)


if __name__=='__main__':
    main()
