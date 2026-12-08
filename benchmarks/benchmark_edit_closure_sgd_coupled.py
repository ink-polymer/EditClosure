"""Condition a closed SGD transition model on learned slot activity relations."""

import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_repair as repair
from . import edit_closure_noisy_dialogue as noisy
from . import edit_closure_robust_switch as robust
from .benchmark_edit_closure_sgd_information import information
from .edit_closure_dialogue import fit_reader, read_split


STRENGTHS = (0.,.10,.25,.5,.8,1.2)
POLICIES = ('terminal','mi','ec2','frozen')


def learn_relations(training):
    counts = defaultdict(lambda:np.zeros((3,3)))
    for d in training:
        pairs = list(combinations(sorted(range(len(d.slots)),key=lambda j:d.slots[j]),2))
        for row in d.turns:
            for i,j in pairs:
                counts[d.slots[i],d.slots[j]][min(2,row.reference[i]),min(2,row.reference[j])] += 1.
    relations = {}
    for names, matrix in counts.items():
        n = matrix.sum()
        if n < 40.:
            continue
        p = (matrix+2.)/(n+18.)
        ratio = np.log(p/(p.sum(axis=0)[None,:]*p.sum(axis=1)[:,None]))
        relations[names] = np.clip(ratio,-2.,2.)*(n/(n+200.))
    return relations


def activity(rows):
    """Per activity class, return value MAP, total mass and squared mass."""
    predicted = np.column_stack((np.zeros(len(rows),dtype=int),np.ones(len(rows),dtype=int),2+rows[:,2:].argmax(axis=1)))
    peak = np.take_along_axis(rows,predicted,axis=1)
    mass = np.column_stack((rows[:,:2],rows[:,2:].sum(axis=1)))
    squared = np.column_stack((rows[:,:2]**2,(rows[:,2:]**2).sum(axis=1)))
    return predicted,peak,mass,squared


def inference(prefix, slots, relations, strengths, frozen):
    if len(slots)>6:
        raise ValueError('The pinned SGD development schema exceeds six categorical slots')
    configurations = np.asarray(list(product(range(3),repeat=len(slots))),dtype=int)
    potentials = np.zeros(len(configurations))
    for i,j in combinations(sorted(range(len(slots)),key=lambda j:slots[j]),2):
        weights = relations.get((slots[i],slots[j]))
        if weights is not None:
            potentials += weights[configurations[:,i],configurations[:,j]]
    coupling = np.exp(np.asarray(strengths)[:,None]*potentials[None,:])
    view = [activity(p[None,:]) for p in prefix.posterior]
    ordinary = [np.stack([a[0,c] for a in values])
                for c,values in zip(configurations.T,view,strict=True)]
    base = np.stack(ordinary,axis=0)
    normalization = coupling@base[:,2].prod(axis=0)
    rank = np.zeros((len(strengths),len(prefix.anchors),3))
    actual = np.zeros_like(rank[:,:,0])
    for index,(i,(_, prior, keep, writes)) in enumerate(prefix.anchors):
        joint,_,_,_ = noisy.joint_readout(prior,keep,writes,repair.RATE)
        after,peak,mass,squared = activity(joint[2:])
        options = configurations[:,i]
        others = np.arange(len(slots)) != i
        base_peak = base[others,1].prod(axis=0)
        base_mass = base[others,2].prod(axis=0)
        base_square = base[others,3].prod(axis=0)
        legible = coupling[:,None,:]*base_peak*peak[:,options]
        winning = legible.argmax(axis=2)
        maxes = legible.max(axis=2)
        p_y = (coupling*base_mass)@mass[:,options].T/normalization[:,None]
        square_y = (coupling**2*base_square)@squared[:,options].T/normalization[:,None]**2
        rank[:,index,0] = maxes.sum(axis=1)/normalization
        rank[:,index,2] = -(.5*(p_y**2-square_y)*p_y).sum(axis=1)
        for k,winners in enumerate(winning):
            factor = np.bincount(options,weights=coupling[k]*base_mass,minlength=3)
            marginals = joint[:,np.arange(joint.shape[1])]*factor[np.minimum(2,np.arange(joint.shape[1]))]/normalization[k]
            rank[k,index,1] = information(marginals,marginals.sum(axis=1))
            answers = base[:,0,winners].astype(int)
            answers[i] = after[np.arange(len(after)),options[winners]]
            success = (answers.T == prefix.reference).all(axis=1)
            actual[k,index] = ((1.-repair.RATE)*success[prefix.fields[index]-2]+repair.RATE*success.mean())
    record = []
    for observed, scores in zip(actual,rank,strict=True):
        choices = [int(np.argmax(scores[:,i])) for i in range(3)]
        record.append([*(float(observed[q]) for q in choices),float(observed[frozen]),float(observed.max())])
    return np.asarray(record),actual,bool(np.any(potentials))


def out_of_fold(training, dev, rule):
    picks = {}
    groups = [d.key[0] for d in dev]
    for a,b in GroupKFold(n_splits=5).split(dev,groups=groups):
        fit = [*training,*(dev[i] for i in a)]
        simple = repair.fit_control([dev[i] for i in a],True)
        generic = repair.fit_control(fit,False)
        ref = robust.fit([repair.state(r,simple,generic) for r in fit])
        examples = [repair.state(dev[i],simple,generic) for i in b]
        for q,row,x in zip(b,examples,robust.forecasts(examples,ref),strict=True):
            picks[dev[q].key] = robust.selected(row,x,rule)
    return picks


def run(args):
    past = json.loads(args.prior.read_bytes())
    train,_,manifest = read_split(args.data/'train')
    dev,_,development = read_split(args.data/'dev')
    if [manifest,development] != past['datasets'][:2]:
        raise ValueError('Use the pinned original SGD train/development files')
    hasher,reader,_ = fit_reader(train)
    train_rows = list(repair.build(noisy.collect(train,hasher,reader),past['floor']['floor']))
    raw_dev = [p for p in noisy.collect(dev,hasher,reader) if len(p.anchors)>1]
    dev_rows = list(repair.build(raw_dev,past['floor']['floor']))
    control = out_of_fold(train_rows,dev_rows,past['winner']['setting'])
    slots = {(d.cluster,d.service):d.slots for d in dev}
    relations = learn_relations(train)
    receipts, supported = [], []
    for p,b in zip(raw_dev,dev_rows,strict=True):
        adjusted = noisy.condition(p,past['floor']['floor'])
        result,actual,applicable = inference(adjusted,slots[p.cluster,p.service],relations,STRENGTHS,control[b.key])
        if not np.allclose(actual[0],b.exact,atol=1e-12,rtol=0.):
            raise ValueError('Zero coupling does not replay the fixed one-read slot decoder')
        receipts.append(result)
        supported.append(applicable)
    ledger = np.asarray(receipts)
    values = ledger.mean(axis=0)
    metrics = (*POLICIES,'oracle')
    evidence = []
    for strength,row,trace in zip(STRENGTHS,values,np.moveaxis(ledger,1,0),strict=True):
        same_read = trace[:,3]-ledger[:,0,3]
        evidence.append({'coupling':strength,**dict(zip(metrics,row.tolist(),strict=True)),
                         'frozen_gain':float(same_read.mean()),
                         'frozen_improved':int(np.count_nonzero(same_read>1e-12)),
                         'frozen_regressed':int(np.count_nonzero(same_read< -1e-12)),
                         'frozen_changed_dialogues':len({r.key[0] for r,d in zip(dev_rows,same_read,strict=True)
                                                         if abs(d)>1e-12})})
    result = {'train_dialogues':len(train),'development_frames':len(dev_rows),'supported_frames':sum(supported),
              'learned_pairs':len(relations),'strengths':STRENGTHS,'methods':metrics,'rows':evidence,
              'records':[{'key':r.key,'expected':ledger.tolist()} for r,ledger in zip(dev_rows,receipts,strict=True)],
              'source':sha(Path(__file__)),'prior':sha(args.prior)}
    atomic_json(args.output,result)
    print({k:v for k,v in result.items() if k!='records'},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','prior','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
