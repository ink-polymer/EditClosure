"""Inspect and refit the Frames post-read source gate, holding read addresses fixed."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_read_utility as prev
from . import edit_closure_frames_report_gate as model


engine = prev.decode
ROOT = prev.prior.data.RESULTS / 'edit_closure_frames_read_utility_20261206'
FAMILY = prev.FAMILY + 36


def upstream(folder):
    lock = prev.read_json(ROOT/'freeze.json')
    sources = {'heads': ROOT/'heads.joblib', 'runner': prev.__file__, 'implementation': prev.model.__file__,
               'decoder': folder/'previous-selector-source/edit_closure_frames_challenger.py'}
    if any(lock[k] != sha(p) for k,p in sources.items()) or (lock['source_gate'], lock['state_gate']) != (.25, .02):
        raise ValueError('Unexpected previous policy or source')
    return joblib.load(ROOT/'heads.joblib'), lock


def with_gate(heads, gate):
    a, s, g, ch, p, m = heads
    return a, s, g, ch, model.GatedConfirmation(p.vectorizer, p.model, p.include_disputed, p.acquisition, gate), m


def inspect_four(cases, heads, floor):
    a, s, _, ch, probe, m = heads
    named = {tuple(r['key']): r for r in prev.read_json(prev.ROOT/'five-errors-before.json')['cases']
             if r['gate_gain_if_report_matches'] <= .25}
    report = []
    for public, past, turn in cases:
        target = named.get(public.key)
        if not target:
            continue
        q = tuple(target['true_address'])
        before = engine.before(public,a,s,ch,m,include_disputed=True)
        fallback, _, _, pending = before
        paid = engine.select(fallback,pending,probe,floor)[0]
        c, = [c for c in pending if c.address == q and c.link == target['reference_index']]
        row = probe.vectorizer.transform([c.features])
        classes = list(probe.model.classes_)
        alt, inc = classes.index('alternative'), classes.index('incumbent')
        terms = row.toarray()[0] * (probe.model.coef_[alt]-probe.model.coef_[inc])
        impact = dict(zip(probe.vectorizer.get_feature_names_out(), terms.tolist(), strict=True))
        probabilities = dict(zip(classes, probe.model.predict_proba(row)[0].tolist(), strict=True))
        intercept = probe.model.intercept_[alt]-probe.model.intercept_[inc]
        assert np.isclose(intercept + sum(impact.values()), np.log(probabilities['alternative']/probabilities['incumbent']))
        response = prev.native.read_log(past,q)
        peers = [p.frame for p in pending if p.link == c.link and p.address[1] == q[1]
                 and set(c.signature).intersection(prev.native.read_log(past,p.address))]
        src, refs = prev.native.target(turn,public)
        assert refs[c.link] == c.frame and c.incumbent != c.frame and c.frame in peers
        _,_,predict,_,_,_ = engine.compile_one(public,a,s,ch,probe,m,floor,prepared=before,address=q,trip=False)
        _,_,_,eligible = predict(response)
        new_gain, = [g for option,g in eligible if option == c]
        _, factual, _ = prev.evaluate_address((public,past,turn),heads,floor,.25,before,q)
        report.append({'key': public.key, 'forced':q,'paid':paid,'source':c.frame,'incumbent':c.incumbent,
                       'true_prior':float(c.features['prior_alternative']),'old_prior':float(c.features['prior_incumbent']),
                       'old_probs':probabilities, 'old_gain':probabilities['alternative']-probabilities['incumbent'],
                       'new_gain':new_gain,'clean_output':factual[1][c.link], 'matching_nominees':peers,
                       'public_features':c.features,'log_odds_contributions':impact,'intercept':float(intercept)})
    assert len(report) == 4
    return report


def fit(args, corpus, vec, split):
    folder = args.output
    heads, old = upstream(folder)
    floor, margin = old['read_floor'], old['source_gate']
    groups = {s:list(prev.confidence.run_cases(corpus,vec,split['roster'][s],heads[0]))
              for s in ('rank_fit','gate_fit','select')}
    atomic_json(folder/'four-before.json',inspect_four(groups['select'],heads,floor))
    train, train_stats = model.examples(groups['rank_fit'],heads,floor)
    cal, cal_stats = model.examples(groups['gate_fit'],heads,floor)
    print('Fitting gate on matching reports', train_stats, cal_stats, flush=True)
    trials = []
    candidates = {}
    for kind in ('linear','trees'):
        gate = model.fit(train,cal,kind)
        for mix in (.5,1.):
            name = f'{kind}_{mix:g}'
            candidates[name] = with_gate(heads,replace(gate,mix=mix))
            rows = prev.prior.previous_run.replay(groups['select'],*candidates[name],floor,(margin,))[margin]
            points = prev.confidence.point_table(rows)
            trials.append({'name':name,'state':points['candidate'][0],'source':points['candidate'][1],
                           'temperature':gate.temperature, **prev.prior.previous_run.summarize(rows)})
    # Select on the whole development fold, independently of the four forced reads.
    rows = prev.prior.previous_run.replay(groups['select'],*heads,floor,(margin,))[margin]
    baseline = prev.confidence.point_table(rows)['candidate']
    safe = [t for t in trials if t['state'] >= baseline[0]-1e-10]
    best = max(safe or trials,key=lambda t:(t['source'],t['state']))
    selected = candidates[best['name']]
    atomic_json(folder/'four-after.json',inspect_four(groups['select'],selected,floor))
    with atomic_binary(folder/'heads.joblib',replace=False) as stream:
        joblib.dump(selected,stream,compress=3)
    atomic_json(folder/'freeze.json',{'stage':'trained_post_read_source_gate','heads':sha(folder/'heads.joblib'),
                'runner':sha(__file__),'implementation':sha(model.__file__),'decoder':sha(engine.__file__),
                'previous':sha(ROOT/'freeze.json'),'split':sha(prev.prior.lineage.PREVIOUS/'split.json'),
                'read_floor':floor,'source_gate':margin,'state_gate':old['state_gate'],'one_read':True,
                'family':FAMILY,'bootstrap':500000,'train':train_stats,'calibration':cal_stats,
                'development_old':baseline,'selection':best,'trials':trials})
    print('Frozen',best,flush=True)


def evaluate(args, corpus, vec, split, parent):
    folder, phase = args.output,args.action
    lock = prev.read_json(folder/'freeze.json')
    for key,path in {'runner':__file__,'implementation':model.__file__,'decoder':engine.__file__,
                     'heads':folder/'heads.joblib','previous':ROOT/'freeze.json','split':prev.prior.lineage.PREVIOUS/'split.json'}.items():
        assert lock[key] == sha(path)
    heads = joblib.load(folder/'heads.joblib')
    keys = split['roster']['confirm'] if phase=='confirm' else parent['roster']['test']
    cases = prev.confidence.run_cases(corpus,vec,keys,heads[0])
    rows = prev.prior.previous_run.replay(cases,*heads,lock['read_floor'],(.25,))[.25]
    before = prev.read_pairs(ROOT,phase)
    for old,new in zip(before,rows,strict=True):
        assert tuple(old['key']) == new['key'] and tuple(old['address']) == new['address']
        assert old['copy_labels'] == new['copy_labels']
        for arm in ('fixed_plan','rules_on_independent','trippy_mpnet'):
            assert old['outcomes'][arm] == new['outcomes'][arm]
    result = prev.prior.scorer.score(rows,{'roster':{'test':keys},'family':FAMILY,'bootstrap_draws':500000})
    result.pop('factorial_prediction_change_frames')
    values = np.stack((prev.prior.scorer.points(rows)[:,0],prev.prior.scorer.points(before)[:,0]),axis=1)
    paired = [{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
    change = prev.prior.scorer.stats.comparisons(paired,values,{'metrics':['state','copy_source'],
                                                  'controls':['previous_gate']},FAMILY)
    result.update(prev.prior.previous_run.summarize(rows),against_previous_gate=change,
                  all_read_addresses_and_control_scores_identical=True,freeze=sha(folder/'freeze.json'))
    prev.prior.dev.write_records(folder/f'{phase}-paired.json.gz',rows)
    atomic_json(folder/f'{phase}-scores.json',result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('fit','confirm','outer'))
    for name in ('archive','weights','cache','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    corpus,vec,split,parent = prev.inputs(args,outer=args.action=='outer')
    if args.action=='fit':
        fit(args,corpus,vec,split)
    else:
        evaluate(args,corpus,vec,split,parent)


if __name__ == '__main__':
    main()
