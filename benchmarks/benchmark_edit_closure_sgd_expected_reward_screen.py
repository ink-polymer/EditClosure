"""Screen a frozen expected-reward selector on disjoint archived SGD dialogues."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_expected_reward as reward
from . import benchmark_edit_closure_sgd_temporal_screen as original
from . import benchmark_edit_closure_sgd_temporal_selection as temporal
from . import benchmark_edit_closure_sgd_terminal_calibration as calibrated
from . import edit_closure_noisy_dialogue as noisy
from .edit_closure_dialogue import plans, read_split


BASELINES = (*original.BASELINES, 'temporal')
SALT = 'editclosure-sgd-reward-screen-20261124-v1'


def sources():
    return {**original.identities(),Path(__file__).name:sha(__file__),Path(reward.__file__).name:sha(reward.__file__)}


def freeze(args):
    earlier = original.read_json(args.prior_freeze)
    previous_roster = original.read_json(args.previous_roster)
    if (earlier['model']!=sha(args.baseline) or earlier['sources']!=original.identities()
            or previous_roster['freeze']!=sha(args.prior_freeze) or earlier['cohorts']!=sha(args.cohorts)):
        raise ValueError('The original frozen control and first screen do not match')
    dev = original.read_json(args.development)
    if (dev['implementation']!=sha(reward.__file__) or any(
            dev['sources'][k]!=earlier['inputs'][k] for k in ('prior','calibrated','temporal'))):
        raise ValueError('The new development rule does not use the original input and decoder')
    rule = dev['best']['rule']
    if dev['best']!=dev['rules'][dev['chosen_index']] or tuple(rule) not in reward.RULES:
        raise ValueError('Use the locked rule from the selected development configuration')
    baseline = joblib.load(args.baseline)
    data = [read_split(args.data/name) for name in ('train','dev')]
    if [part[2] for part in data]!=earlier['datasets'][:2]:
        raise ValueError('The original fitting and development data changed')
    fits = [list(temporal.collect(plans(part[0],baseline['hasher'],baseline['reader']),baseline['floor'],
                                 baseline['parameters'])) for part in data]
    if [len(part) for part in fits]!=earlier['frames'] or dev['data']!={'train':len(fits[0]),'dev':len(fits[1])}:
        raise ValueError('The new and old selectors do not have matched training frames')
    expected = {tuple(r['key']):r['values'] for r in dev['records']}
    for f in fits[1]:
        np.testing.assert_array_equal(f.returns, expected.pop(f.key))
    if expected:
        raise ValueError('Some development frames are missing from the refit')
    model = reward.fit([*fits[0],*fits[1]])
    joblib.dump(model,args.model,compress=3)
    atomic_json(args.freeze,{'model':sha(args.model),'baseline':sha(args.baseline),'roster':sha(args.previous_roster),
                            'prior_freeze':sha(args.prior_freeze),'candidate_rule':rule,'sources':sources(),
                            'cohorts':sha(args.cohorts),'development':sha(args.development),
                            'datasets':earlier['datasets'],'sampling':{'count':original.SAMPLE,'salt':SALT}})
    print('Candidate and controls frozen before scoring:',sha(args.freeze),flush=True)


def roster(archived, used):
    banned = set().union(*(set(r) for r in used.values()))
    result = {}
    for name in original.COHORTS:
        ids = {r['dialogue'] for r in archived[name]}-banned
        if len(ids)<original.SAMPLE:
            raise ValueError('Not enough distinct archived dialogues for a disjoint replay')
        result[name] = sorted(ids,key=lambda d:sha256(f'{SALT}:{name}:{d}'.encode()).digest())[:original.SAMPLE]
    return result


def replay(dialogues, archived, ids, baseline, model, rule):
    ids = set(ids)
    historic = {(r['dialogue'],r['service'],r['turn']):r for r in archived if r['dialogue'] in ids}
    fit_text = set(baseline['fit_text'])
    public,raw_list,old = [],[],[]
    chosen_dialogues = [d for d in dialogues if d.cluster in ids]
    for d,edits in plans(chosen_dialogues,baseline['hasher'],baseline['reader']):
        if noisy.fingerprint(d) in fit_text:
            raise ValueError('A screening transcript is present among fitted samples')
        for raw in calibrated.prefixes([(d,edits)],baseline['parameters']):
            stub,features = original.public_frame(raw,d,baseline['floor'])
            previous = historic.pop(stub.old.key)
            if stub.old.history!=tuple(map(tuple,previous['history'])):
                raise ValueError('The recorded historical candidates changed')
            public.append((stub,features))
            raw_list.append(raw)
            old.append(previous)
    if historic or {r.old.key[0] for r,_ in public}!=ids:
        raise ValueError('Screen sample did not exactly match its archived dialogue roster')
    choices = list(original.predictions(public,old,baseline))
    examples = [temporal.Example(r.old.key,r.old.history,(r.features,x),r.old.exact,r.old.available_gain) for r,x in public]
    for c in choices:
        c['temporal'] = c.pop('editclosure')
    anchor,risk,margin = rule
    anchors = [c[anchor] for c in choices]
    estimates = reward.expected_gains(examples,model)
    hazards = reward.expected_harm(examples,anchors,model)
    winners = [reward.choose(r,g,h,q,risk,margin)
               for r,g,h,q in zip(examples,estimates,hazards,anchors,strict=True)]
    # Actual paid values and state labels are first used here, after every address is fixed.
    for frame,raw,c,q,previous in zip(examples,raw_list,choices,winners,old,strict=True):
        c['editclosure'] = q
        factual = noisy.condition(raw,baseline['floor'])
        returns = calibrated.returns(factual,original.repair.RATE)
        actual = {m:returns[j] for m,j in c.items()}
        actual['archived_robust'] = previous['expected']['replan']
        yield {'key':frame.key,'history':frame.history,'selected':c,'expected':actual,'field_values':returns}


def metrics(rows):
    methods = ('editclosure',*BASELINES)
    outcomes = np.asarray([[r['expected'][j] for j in methods] for r in rows])
    differences = outcomes[:,0,None]-outcomes[:,1:]
    groups = defaultdict(lambda:np.zeros(1+len(BASELINES)))
    for row,delta in zip(rows,differences,strict=True):
        groups[row['key'][0]] += np.r_[1.,delta]
    matrix = np.asarray(list(groups.values()))
    rng = np.random.default_rng(63220)
    boots = []
    for _ in range(100):
        picked = rng.integers(len(matrix),size=(2000,len(matrix)))
        total = matrix[picked].sum(axis=1)
        boots.append(total[:,1:]/total[:,:1])
    tail = .025/(len(original.COHORTS)*len(BASELINES))
    intervals = np.quantile(np.concatenate(boots),(tail,1.-tail),axis=0).T
    return {'frames':len(rows),'dialogues':len(groups),
            'accuracy':dict(zip(methods,outcomes.mean(axis=0).tolist(),strict=True)),
            'paired':{m:{'point':float(d.mean()),'interval':limits.tolist(),
                         'improved':int((d>1e-12).sum()),'regressed':int((d< -1e-12).sum())}
                      for m,d,limits in zip(BASELINES,differences.T,intervals,strict=True)}}


def screen(args):
    lock = original.read_json(args.freeze)
    if lock['sources']!=sources() or any(lock[k]!=sha(getattr(args,k)) for k in ('model','baseline','cohorts')):
        raise ValueError('Frozen candidate, baseline, or cohort artifacts changed')
    if lock['roster']!=sha(args.previous_roster):
        raise ValueError('The first screening roster changed')
    previous = original.read_json(args.previous_roster)['roster']
    historic = original.read_json(args.cohorts)
    if historic['datasets']!=lock['datasets']:
        raise ValueError('Incompatible SGD source partitions')
    ids = roster(historic['records'],previous)
    atomic_json(args.roster,{'roster':ids,'freeze':sha(args.freeze),'excluded_roster':lock['roster']})
    model,baseline = joblib.load(args.model),joblib.load(args.baseline)
    records,values = {},{}
    for (name,part),manifest in zip(original.COHORTS.items(),lock['datasets'][2:],strict=True):
        data,_,identity = read_split(args.data/part,multi=True)
        if identity!=manifest:
            raise ValueError('Screen source no longer matches the recorded file digests')
        records[name] = list(replay(data,historic['records'][name],ids[name],baseline,model,lock['candidate_rule']))
        values[name] = metrics(records[name])
        print(name,values[name],flush=True)
    atomic_json(args.output,{'records':records,'results':values,'model':lock['model'],'roster':sha(args.roster),
                             'family_size':len(original.COHORTS)*len(BASELINES),'historical_cohorts':True})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest='mode',required=True)
    for m,inputs,outputs in (('freeze',('prior_freeze','development'),('model','freeze')),
                             ('screen',('model','freeze'),('roster','output'))):
        command = mode.add_parser(m)
        for k in ('data','baseline','previous_roster','cohorts',*inputs,*outputs):
            command.add_argument('--'+k.replace('_','-'),dest=k,type=Path,required=True)
        command.set_defaults(outputs=outputs)
    args = cli.parse_args()
    if any(getattr(args,k).exists() for k in args.outputs):
        cli.error('Use fresh artifact paths')
    (freeze if args.mode=='freeze' else screen)(args)
