"""Freeze the latest SGD selectors, then replay two preselected historical cohorts."""

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_paired_selection as paired
from . import benchmark_edit_closure_sgd_repair as repair
from . import benchmark_edit_closure_sgd_temporal_selection as temporal
from . import benchmark_edit_closure_sgd_terminal_calibration as calibrated
from . import edit_closure_noisy_dialogue as noisy
from . import edit_closure_robust_switch as robust
from .edit_closure_dialogue import fit_reader, plans, read_split


COHORTS = {'official':'test','unused_multi_service':'train'}
BASELINES = (*paired.BASELINES, 'paired_selection', 'matched_temporal_pointwise', 'archived_robust')
SAMPLE = 384
SAMPLE_SALT = 'editclosure-sgd-temporal-screen-20261124-v1'
BOOTSTRAP = 100_000


def identities():
    modules = (temporal, paired, repair, calibrated, noisy, robust)
    return {Path(p).name:sha(p) for p in (__file__, *(m.__file__ for m in modules))}


def read_json(path):
    return json.loads(path.read_bytes())


def training_data(args):
    prior = read_json(args.prior)
    decoder = read_json(args.calibrated)
    earlier = read_json(args.paired)
    receipt = read_json(args.temporal)
    development_sources = {'prior':sha(args.prior),'calibrated':sha(args.calibrated),'archive':sha(args.paired)}
    if (receipt['sources'] != development_sources
            or receipt['implementation']!=sha(temporal.__file__)
            or earlier['implementation']!=sha(paired.__file__)
            or decoder['source']!=sha(calibrated.__file__)):
        raise ValueError('Frozen temporal configuration does not match its development receipts')
    train,dev = [read_split(args.data/name) for name in ('train','dev')]
    if [train[2],dev[2]]!=prior['datasets'][:2]:
        raise ValueError('Use the original fitting and development partitions')
    training_fingerprints = {noisy.fingerprint(d) for d in train[0]}
    development_fingerprints = {noisy.fingerprint(d) for d in dev[0]}
    if training_fingerprints & development_fingerprints:
        raise ValueError('A development transcript is present in training')
    hasher,reader,training = fit_reader(train[0])
    if training!=decoder['training']['reader']:
        raise ValueError('The text reader has changed')
    parameters = decoder['arms']['query_likelihood']['parameters']
    floor = prior['floor']['floor']
    parts = [list(plans(d[0],hasher,reader)) for d in (train,dev)]
    return (parts,hasher,reader,parameters,floor,training_fingerprints|development_fingerprints,
            prior,earlier,receipt)


def freeze(args):
    parts,hasher,reader,parameters,floor,fingerprints,prior,earlier,receipt = training_data(args)
    design, mode, threshold = receipt['winner']['rule']
    if (design,mode)!=('temporal_text','listwise') or receipt['alternatives'][receipt['best_index']]!=receipt['winner']:
        raise ValueError('A new ranked development rule requires a new screen protocol')
    train,dev = [list(temporal.collect(trajectories,floor,parameters)) for trajectories in parts]
    public = [*train,*dev]
    x,y,lengths = temporal.training_view(public,temporal.DESIGNS.index(design))
    listwise = temporal.listwise_model(x,y,lengths)
    centered = np.concatenate([r.returns-r.returns.mean() for r in public])
    sample_weight = np.repeat([np.ptp(r.returns) for r in public], lengths)/np.repeat(lengths,lengths)
    pointwise = paired.tree(12,43).fit(x,centered,sample_weight=sample_weight)

    train_old,dev_old = [list(paired.collect(trajectories,floor,parameters)) for trajectories in parts]
    labelled = [*train_old,*dev_old]
    legacy = repair.fit_control([r.old for r in dev_old],True)
    generic = repair.fit_control([r.old for r in labelled],False)
    baseline_fit = robust.fit([repair.state(r.old,legacy,generic) for r in labelled])
    earlier_fit = paired.fit(labelled)
    fitted = {'hasher':hasher,'reader':reader,'parameters':parameters,'floor':floor,'listwise':listwise,
              'pointwise':pointwise,'baseline':baseline_fit,'legacy':legacy,'generic':generic,'earlier':earlier_fit,
              'fit_text':sorted(fingerprints),'earlier_rule':earlier['winner']['rule'],
              'robust_rule':prior['winner']['setting'],'threshold':threshold,'source':identities()}
    joblib.dump(fitted,args.model,compress=3)
    atomic_json(args.freeze,{'model':sha(args.model),'sources':identities(),'threshold':threshold,
                            'candidate_rule':receipt['winner']['rule'],'baseline_rules':{'robust':fitted['robust_rule'],
                                                                                     'paired':fitted['earlier_rule']},
                            'inputs':{name:sha(getattr(args,name)) for name in ('prior','calibrated','paired','temporal')},
                            'datasets':prior['datasets'],'cohorts':sha(args.cohorts),
                            'sampling':{'dialogues_per_cohort':SAMPLE,'salt':SAMPLE_SALT},
                            'frames':[len(train),len(dev)],'family_size':len(COHORTS)*len(BASELINES)})
    print('Locked SGD model, thresholds and sample rule',sha(args.freeze),flush=True)


def freeze_roster(archived):
    """Rank fixed dialogue identifiers only, without consulting outcomes or read values."""
    roster = {}
    for name in COHORTS:
        ids = {r['dialogue'] for r in archived[name]}
        if len(ids)<SAMPLE:
            raise ValueError(f'Archived cohort {name} has too few independently sampled dialogues')
        roster[name] = sorted(ids,key=lambda d:sha256(f'{SAMPLE_SALT}:{name}:{d}'.encode()).digest())[:SAMPLE]
    return roster


def public_frame(raw, d, floor):
    p = noisy.condition(replace(raw,fields=(),reference=()),floor)
    distinct,legacy,basic,expected,effect,policies,_,_ = repair.covariates(p)
    historical = tuple((i,a[0]) for i,a in p.anchors)
    key = (p.cluster,p.service,p.turn)
    filler = np.zeros(len(historical))
    stub = repair.Frame(key,historical,distinct,legacy,basic,expected,effect,policies,0,filler,filler,filler)
    common = np.column_stack((distinct,paired.response_profiles(p)))
    enriched = np.column_stack((common,temporal.text_witnesses(p,d)))
    return paired.Frame(stub,common),enriched


def predictions(public, older, model):
    baseline_rows = [repair.state(r.old,model['legacy'],model['generic']) for r,_ in public]
    strong = [robust.selected(r,val,model['robust_rule']) for r,val in
              zip(baseline_rows,robust.forecasts(baseline_rows,model['baseline']),strict=True)]
    earlier = paired.forecasts([r for r,_ in public],strong,model['earlier'])
    enriched = np.concatenate([x for _,x in public])
    views = np.cumsum([len(x) for _,x in public[:-1]])
    logits = np.split(sum(.08*tree.predict(enriched) for tree in model['listwise']),views)
    pointwise = np.split(6.*model['pointwise'].predict(enriched),views)
    for (frame,_),baseline,anchor,pred,score,point,archived in zip(public,baseline_rows,strong,earlier,logits,pointwise,older,strict=True):
        choices = {**baseline.controls,'robust':anchor,'matched_pointwise':int(pred[:,0].argmax())}
        choices['paired_selection'] = paired.choose(anchor,choices,pred,model['earlier_rule'])
        choices['matched_temporal_pointwise'] = temporal.select(point,frame.old.available_gain,anchor,model['threshold'])
        choices['archived_robust'] = archived['selected']['replan']
        choices['editclosure'] = temporal.select(score,frame.old.available_gain,anchor,model['threshold'])
        if not all(0<=q<len(frame.old.history) for q in choices.values()):
            raise ValueError(f'Invalid one-read address on {frame.old.key}')
        yield choices


def screen_group(dialogues, archived, ids, model):
    roster = set(ids)
    expected = {(r['dialogue'],r['service'],r['turn']):r for r in archived if r['dialogue'] in roster}
    fit = set(model['fit_text'])
    public, factual, previous = [], [], []
    subset = [d for d in dialogues if d.cluster in roster]
    for d,edits in plans(subset,model['hasher'],model['reader']):
        if noisy.fingerprint(d) in fit:
            raise ValueError('A screening trajectory was used to fit this selector')
        for raw in calibrated.prefixes([(d,edits)],model['parameters']):
            a,x = public_frame(raw,d,model['floor'])
            old = expected.pop(a.old.key)
            if a.old.history!=tuple(map(tuple,old['history'])):
                raise ValueError(f'Historical candidate set changed on {a.old.key}')
            public.append((a,x))
            factual.append(raw)
            previous.append(old)
    if expected or {a.old.key[0] for a,_ in public}!=roster:
        raise ValueError('The replay missed an archived frame or dialogue')
    selected = list(predictions(public,previous,model))
    for (a,_),raw,picks,old in zip(public,factual,selected,previous,strict=True):
        p = noisy.condition(raw,model['floor'])
        scores = calibrated.returns(p,repair.RATE)
        result = {k:scores[q] for k,q in picks.items()}
        result['archived_robust'] = old['expected']['replan']
        yield {'key':a.old.key,'history':a.old.history,'selected':picks,'expected':result,'field_values':scores}


def summarize(rows):
    methods = ('editclosure',*BASELINES)
    blocks = defaultdict(lambda:np.zeros(1+len(BASELINES)))
    scores = []
    for row in rows:
        outcome = np.asarray([row['expected'][m] for m in methods])
        scores.append(outcome)
        blocks[row['key'][0]] += np.r_[1.,outcome[0]-outcome[1:]]
    matrix = np.asarray(list(blocks.values()))
    if len(matrix)!=SAMPLE:
        raise ValueError('Screening must preserve the precommitted dialogue sample size')
    rng = np.random.default_rng(63219)
    draws = []
    for _ in range(BOOTSTRAP//2000):
        indices = rng.integers(len(matrix),size=(2000,len(matrix)))
        summed = matrix[indices].sum(axis=1)
        draws.append(summed[:,1:]/summed[:,:1])
    tail = .025/(len(COHORTS)*len(BASELINES))
    interval = np.quantile(np.concatenate(draws),(tail,1.-tail),axis=0).T
    matrix = np.asarray(scores)
    gains = matrix[:,0,None]-matrix[:,1:]
    return {'frames':len(rows),'dialogues':len(blocks),
            'accuracy':dict(zip(methods,matrix.mean(axis=0).tolist(),strict=True)),
            'paired':{m:{'point':float(gains[:,i].mean()),'interval':interval[i].tolist(),
                         'improved':int((gains[:,i]>1e-12).sum()),'regressed':int((gains[:,i]<-1e-12).sum())}
                      for i,m in enumerate(BASELINES)}}


def screen(args):
    locked = read_json(args.freeze)
    if (locked['model']!=sha(args.model) or locked['sources']!=identities()
            or locked['cohorts']!=sha(args.cohorts)):
        raise ValueError('The precommitted model or executable changed')
    model = joblib.load(args.model)
    historic = read_json(args.cohorts)
    if historic['datasets']!=locked['datasets']:
        raise ValueError('Mismatched SGD evaluation partitions')
    roster = freeze_roster(historic['records'])
    atomic_json(args.roster,{'roster':roster,'model':locked['model'],'archived':sha(args.cohorts),'freeze':sha(args.freeze)})
    records,results = {},{}
    for (label,partition),manifest in zip(COHORTS.items(),locked['datasets'][2:],strict=True):
        dialogues,_,identity = read_split(args.data/partition,multi=True)
        if identity!=manifest:
            raise ValueError(f'Current raw release differs for {label}')
        rows = list(screen_group(dialogues,historic['records'][label],roster[label],model))
        records[label] = rows
        results[label] = summarize(rows)
        print(label,results[label],flush=True)
    atomic_json(args.output,{'results':results,'records':records,'roster':sha(args.roster),
                             'model':locked['model'],'independently_fitted':True,'historical_cohorts':True})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode',required=True)
    fitting = modes.add_parser('freeze')
    validation = modes.add_parser('screen')
    for cmd, names, outputs in ((fitting,('data','prior','calibrated','paired','temporal','cohorts'),('model','freeze')),
                                (validation,('data','model','freeze','cohorts'),('roster','output'))):
        for opt in (*names,*outputs):
            cmd.add_argument('--'+opt,type=Path,required=True)
        cmd.set_defaults(outputs=outputs)
    args = parser.parse_args()
    if any(getattr(args,k).exists() for k in args.outputs):
        parser.error('Use fresh output paths')
    (freeze if args.mode=='freeze' else screen)(args)
