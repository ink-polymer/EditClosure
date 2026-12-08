"""Estimate expected terminal correctness differences over all legal SGD reads."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_paired_selection as paired
from . import benchmark_edit_closure_sgd_temporal_selection as temporal
from . import benchmark_edit_closure_sgd_terminal_calibration as calibrated
from . import edit_closure_noisy_dialogue as noisy
from .edit_closure_dialogue import fit_reader, plans, read_split


RULES = tuple(product(('robust','temporal'),(0.,.5,1.,2.),(.005,.02,.05)))


def reward_targets(returns, lengths):
    """Use a weight and distribution whose product preserves reward differences."""
    starts = np.r_[0,np.cumsum(lengths[:-1])]
    gains = returns-np.repeat(np.minimum.reduceat(returns,starts),lengths)
    mass = np.add.reduceat(gains,starts)
    repeated = np.repeat(mass,lengths)
    weights = np.divide(gains,repeated,out=np.repeat(1./lengths,lengths),where=repeated>0.)
    return weights,mass


def fit_share(x, targets, lengths, mass):
    has_gain = mass>0.
    take = np.repeat(has_gain,lengths)
    lengths = lengths[has_gain]
    starts = np.r_[0,np.cumsum(lengths[:-1])]
    x = x[take]
    truth = targets[take]
    weight = np.repeat(mass[has_gain],lengths)
    scores = np.zeros(len(truth))
    trees = []
    for step in range(100):
        q = temporal.probabilities(scores,starts,lengths)
        curvature = np.maximum(q*(1.-q),.025)
        tree = DecisionTreeRegressor(max_leaf_nodes=12,min_samples_leaf=45,random_state=131+step)
        tree.fit(x,(truth-q)/curvature,sample_weight=weight*curvature)
        scores += .08*tree.predict(x)
        trees.append(tree)
    return trees


def frame_features(rows):
    return np.asarray([np.r_[len(r.features[1]),r.features[1].mean(axis=0),
                            r.features[1].max(axis=0),r.features[1].min(axis=0)] for r in rows])


def paired_targets(rows):
    features, harms, weights = [],[],[]
    for r in rows:
        y = r.returns
        i,j = np.nonzero(~np.eye(len(y),dtype=bool))
        features.append(paired.pairs(r.features[1],i,j))
        harms.extend(np.maximum(y[j]-y[i],0.))
        weights.extend(np.full(len(i),1./len(i)))
    return np.concatenate(features),harms,weights


def fit(rows):
    x,y,lengths = temporal.training_view(rows,1)
    share,mass = reward_targets(y,lengths)
    if not np.any(mass>0.):
        raise ValueError('No field-introduced variation in supervised reward')
    mass_estimator = paired.tree(12,43).fit(frame_features(rows),mass)
    pair_x, harm, weight = paired_targets(rows)
    harm_estimator = paired.tree(12,43).fit(pair_x,harm,sample_weight=weight)
    return fit_share(x,share,lengths,mass),mass_estimator,harm_estimator


def expected_gains(rows, model):
    trees,mass,_ = model
    features = [r.features[1] for r in rows]
    lengths = np.asarray([len(x) for x in features])
    starts = np.r_[0,np.cumsum(lengths[:-1])]
    dense = np.concatenate(features)
    logits = sum(.08*tree.predict(dense) for tree in trees)
    allocation = temporal.probabilities(logits,starts,lengths)
    estimate = np.clip(mass.predict(frame_features(rows)),0.,lengths-1.)
    return np.split(allocation*np.repeat(estimate,lengths),starts[1:])


def expected_harm(rows, anchors, model):
    features = []
    for row,q in zip(rows,anchors,strict=True):
        x = row.features[1]
        features.append(paired.pairs(x,np.arange(len(x)),np.full(len(x),q)))
    splits = np.cumsum([len(x) for x in features[:-1]])
    return np.split(np.clip(model[2].predict(np.concatenate(features)),0.,1.),splits)


def choose(row, rewards, harms, anchor, risk, margin):
    relevance = rewards-rewards[anchor]-risk*harms
    relevance[anchor] = 0.
    if not row.effect[anchor]:
        relevance[~row.effect] = 0.
    selected = int(relevance.argmax())
    return selected if relevance[selected]>margin else anchor


def develop(train, dev, previous):
    archived = {tuple(r['key']):r for r in previous['records']}
    if len(archived)!=len(dev):
        raise ValueError('The held development frames changed')
    records = [None]*len(dev)
    identifiers = [r.key[0] for r in dev]
    for fold,(a,b) in enumerate(GroupKFold(n_splits=5).split(dev,groups=identifiers),1):
        training = [*train,*(dev[i] for i in a)]
        held = [dev[i] for i in b]
        prior = [archived[r.key] for r in held]
        anchors = {'robust':[r['controls']['robust'] for r in prior],
                   'temporal':[r['choices'][previous['best_index']] for r in prior]}
        models = fit(training)
        ranking = expected_gains(held,models)
        harmful = {k:expected_harm(held,v,models) for k,v in anchors.items()}
        for i,index in enumerate(b):
            row, reference = held[i],prior[i]
            np.testing.assert_array_equal(row.returns,reference['values'])
            if list(map(list,row.history))!=reference['history']:
                raise ValueError('A development history address changed')
            estimates = ranking[i]
            choices = [choose(row,estimates,harmful[k][i],anchors[k][i],lam,margin) for k,lam,margin in RULES]
            records[index] = {'key':row.key,'history':row.history,'values':row.returns.tolist(),
                              'controls':{**reference['controls'],'temporal':anchors['temporal'][i]},
                              'choices':choices,'expected_rewards':estimates.tolist(),
                              'expected_harm':{k:v[i].tolist() for k,v in harmful.items()}}
        print('expected-reward development fold',fold,len(b),'frames',flush=True)
    return records


def summary(rows):
    methods = tuple(rows[0]['controls'])
    base = np.asarray([[r['values'][r['controls'][m]] for m in methods] for r in rows])
    data = np.asarray([[r['values'][i] for i in r['choices']] for r in rows])
    result = []
    for col,rule in enumerate(RULES):
        delta = (data[:,col,None]-base).mean(axis=0)
        result.append({'rule':rule,'accuracy':float(data[:,col].mean()),'minimum':float(delta.min()),
                       'gains':dict(zip(methods,delta.tolist(),strict=True)),
                       'switched':sum(r['choices'][col]!=r['controls'][rule[0]] for r in rows)})
    index = max(range(len(result)),key=lambda i:(result[i]['minimum'],-result[i]['switched']))
    return {'baseline':dict(zip(methods,base.mean(axis=0).tolist(),strict=True)),
            'chosen_index':index,'best':result[index],'rules':result}


def run(args):
    prior = json.loads(args.prior.read_bytes())
    merge = json.loads(args.calibrated.read_bytes())
    previous = json.loads(args.temporal.read_bytes())
    if (previous['implementation']!=sha(temporal.__file__) or merge['source']!=sha(calibrated.__file__)
            or any(previous['sources'][k]!=sha(getattr(args,k)) for k in ('prior','calibrated'))):
        raise ValueError('The decoder and paired development choices must stay frozen')
    train,dev = [read_split(args.data/stage) for stage in ('train','dev')]
    if [train[2],dev[2]]!=prior['datasets'][:2]:
        raise ValueError('Use the original SGD single-service training and developer data')
    if {noisy.fingerprint(r) for r in train[0]} & {noisy.fingerprint(r) for r in dev[0]}:
        raise ValueError('The development partition duplicates fitted text')
    hasher,reader,training = fit_reader(train[0])
    if training!=merge['training']['reader']:
        raise ValueError('The original text reader was not reproduced')
    params = merge['arms']['query_likelihood']['parameters']
    floor = prior['floor']['floor']
    training,development = [list(temporal.collect(plans(part[0],hasher,reader),floor,params)) for part in (train,dev)]
    rows = develop(training,development,previous)
    report = summary(rows)
    print('expected-reward top development rule',report['best'],flush=True)
    atomic_json(args.output,{**report,'data':{'train':len(training),'dev':len(development)},'records':rows,
                             'sources':{name:sha(getattr(args,name)) for name in ('prior','calibrated','temporal')},
                             'implementation':sha(__file__)})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('data','prior','calibrated','temporal','output'):
        parser.add_argument('--'+item,type=Path,required=True)
    paths = parser.parse_args()
    if paths.output.exists():
        parser.error('Use a fresh output path')
    run(paths)
