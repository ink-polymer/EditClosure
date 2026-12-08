"""Rank every legal SGD field using causal text witnesses and grouped terminal rewards."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_paired_selection as paired
from . import benchmark_edit_closure_sgd_repair as repair
from . import benchmark_edit_closure_sgd_terminal_calibration as calibrated
from . import edit_closure_noisy_dialogue as noisy
from .edit_closure_dialogue import TOKEN, fit_reader, mentions, plans, read_split
from .edit_closure_policy_portfolio import relative_features


REVISION_WORDS = frozenset(('rather','instead','change','actually','different','switch','prefer','sorry','wrong'))
NEGATION_WORDS = frozenset(('no','not','never','except','avoid','without','neither'))
DESIGNS = ('prior_features','temporal_text')
MODES = ('listwise','pointwise')
RULES = tuple(product(DESIGNS,MODES,(0.,.10,.25,.50)))


@lru_cache(maxsize=16384)
def spellings(value):
    return tuple(TOKEN.findall(value))


def lexical_turn(user, system, slot, domain):
    slot_words = set(spellings(slot))
    evidence = np.zeros((2,len(domain),4),dtype=bool)
    for side,text in enumerate((user,system)):
        words = spellings(text.casefold())
        for j,value in enumerate(domain[2:],2):
            for start in mentions(words,value):
                context = set(words[max(0,start-5):start+len(spellings(value))+5])
                nearby_before = set(words[max(0,start-4):start])
                evidence[side,j] |= (True, bool(context&slot_words),bool(context&REVISION_WORDS),
                                     bool(nearby_before&NEGATION_WORDS))
    return evidence


def text_witnesses(prefix, dialogue):
    """Read only the current or earlier visible utterances and public schema."""
    modes = [int(p.argmax()) for p in prefix.posterior]
    rows = []
    for i,(time,prior,keep,writes) in prefix.anchors:
        domain = dialogue.domains[i]
        slot = dialogue.slots[i]
        transcript = dialogue.turns[:prefix.turn+1]
        events = np.asarray([lexical_turn(t.user,t.system,slot,domain) for t in transcript])
        split = np.asarray([lexical_turn('',transcript[time].system,slot,domain),
                            lexical_turn(transcript[time].user,'',slot,domain)])
        before = np.concatenate((events[:time],split[:1]),axis=0)
        after = np.concatenate((split[1:],events[time+1:]),axis=0)
        mode = modes[i]
        joint,mass,aware,_ = noisy.joint_readout(prior,keep,writes,repair.RATE)
        mass,aware = mass[2:],aware[2:]
        changes = aware!=mode
        other_valid = np.ones(len(domain),dtype=bool)
        other_valid[:2] = False
        other_valid[mode] = False
        supports = []
        for window in (before,after):
            seen = window[...,0].any(axis=(0,1))
            supports.extend((float(prior@seen),bool(seen[mode]),bool(seen[other_valid].any()),
                             float(mass@seen[aware]),float(mass@(seen[aware]&changes)),
                             float(mass@(seen[aware]&~seen[mode]&changes)),
                             int(seen.sum()),bool(window[:,0,mode,0].any()),
                             bool(window[:,0,other_valid,0].any()),
                             bool(window[:,:,mode,1].any()),
                             bool(window[:,:,other_valid,1].any()),
                             bool(window[:,:,other_valid,2].any()),bool(window[:,:,mode,3].any())))
        recent = events[-1]
        recency = np.arange(1,len(events)+1)[:,None]*events[...,0].any(axis=1)
        latest = recency.max(axis=0)
        supports.extend((bool(recent[0,mode,0]), bool(recent[1,mode,0]),bool(recent[0,other_valid,0].any()),
                         (prefix.turn+1-latest[mode])/(prefix.turn+1),
                         float(np.dot(mass,(latest[aware]>latest[mode])&changes)), bool(latest.max()>time+1),
                         all(value.isdigit() for value in domain[2:]),set(domain[2:])=={'true','false'}))
        rows.append(supports)
    result = np.asarray(rows,dtype=float)
    return np.column_stack((result,relative_features(result)))


@dataclass(frozen=True)
class Example:
    key: tuple
    history: tuple
    features: tuple
    returns: np.ndarray
    effect: np.ndarray


def collect(trajectories, floor, parameters):
    for dialogue,edits in trajectories:
        for raw in calibrated.prefixes([(dialogue,edits)],parameters):
            p = noisy.condition(raw,floor)
            old_profiles = paired.response_profiles(p)
            temporal = text_witnesses(p,dialogue)
            row = next(repair.build([raw],floor))
            common = np.column_stack((row.inputs,old_profiles))
            yield Example(row.key,row.history,(common,np.column_stack((common,temporal))),row.exact,row.available_gain)


def probabilities(logits, starts, lengths):
    centered = logits-np.repeat(np.maximum.reduceat(logits,starts),lengths)
    weights = np.exp(centered)
    return weights/np.repeat(np.add.reduceat(weights,starts),lengths)


def listwise_model(x, targets, lengths):
    """Fit trees to the gradients of cross-entropy over fields inside each prefix."""
    starts = np.r_[0,np.cumsum(lengths[:-1])]
    span = np.maximum.reduceat(targets,starts)-np.minimum.reduceat(targets,starts)
    weights = np.repeat(span,lengths)
    if not np.any(weights):
        raise ValueError('No supervised differences between legal read outcomes')
    truth = probabilities(6.*targets,starts,lengths)
    f = np.zeros(len(x))
    trees = []
    for step in range(100):
        q = probabilities(f,starts,lengths)
        curvature = np.maximum(q*(1.-q),.025)
        response = (truth-q)/curvature
        estimator = DecisionTreeRegressor(max_leaf_nodes=12,min_samples_leaf=45,random_state=131+step)
        estimator.fit(x,response,sample_weight=weights*curvature)
        f += .08*estimator.predict(x)
        trees.append(estimator)
    return trees


def training_view(rows, design):
    return (np.concatenate([r.features[design] for r in rows]),np.concatenate([r.returns for r in rows]),
            np.asarray([len(r.returns) for r in rows]))


def fit_predict(training, held, design):
    x,y,lengths = training_view(training,design)
    test = np.concatenate([r.features[design] for r in held])
    trees = listwise_model(x,y,lengths)
    logits = sum(.08*tree.predict(test) for tree in trees)
    centered = np.concatenate([r.returns-r.returns.mean() for r in training])
    frame_weights = np.repeat([np.ptp(r.returns) for r in training],lengths)/np.repeat(lengths,lengths)
    pointwise = paired.tree(12,43).fit(x,centered,sample_weight=frame_weights).predict(test)
    # Match the approximate six-logit scale used to construct the soft targets.
    boundaries = np.cumsum([len(r.returns) for r in held[:-1]])
    return np.split(np.column_stack((logits,6.*pointwise)),boundaries)


def select(scores, effect, anchor, threshold):
    gains = scores-scores[anchor]
    gains[anchor] = 0.
    if not effect[anchor]:
        gains[~effect] = 0.
    best = int(gains.argmax())
    return best if gains[best]>threshold else anchor


def evaluate(train, dev, archive):
    if len(dev)!=len(archive):
        raise ValueError('The development cohort differs from the calibrated replay')
    baselines = tuple(next(iter(archive.values()))['choices'])
    candidates = [None]*len(dev)
    dialogue = [r.key[0] for r in dev]
    for k,(indices,holdout) in enumerate(GroupKFold(n_splits=5).split(dev,groups=dialogue),1):
        training = [*train,*(dev[i] for i in indices)]
        held = [dev[i] for i in holdout]
        predictions = [fit_predict(training,held,v) for v in range(len(DESIGNS))]
        for index,r,scores in zip(holdout,held,zip(*predictions,strict=True),strict=True):
            frozen = archive[r.key]
            np.testing.assert_array_equal(r.returns,frozen['values'])
            assert r.history==tuple(map(tuple,frozen['history']))
            anchor = frozen['choices']['robust']
            choices = [select(scores[DESIGNS.index(d)][:,MODES.index(m)],r.effect,anchor,t) for d,m,t in RULES]
            candidates[index] = {'key':r.key,'history':r.history,'values':r.returns.tolist(),
                                 'controls':frozen['choices'],'choices':choices,'scores':np.asarray(scores).tolist()}
        print('text-witness fold',k,'development frames',len(held),flush=True)
    observed = np.asarray([[r['values'][p] for p in r['choices']] for r in candidates])
    reference = np.asarray([[r['values'][r['controls'][m]] for m in baselines] for r in candidates])
    summary = []
    for i,rule in enumerate(RULES):
        gain = (observed[:,i,None]-reference).mean(axis=0)
        summary.append({'rule':rule,'accuracy':float(observed[:,i].mean()),'minimum':float(gain.min()),
                        'gain':dict(zip(baselines,gain.tolist(),strict=True)),
                        'switches':sum(r['choices'][i]!=r['controls']['robust'] for r in candidates)})
    best = max(range(len(summary)),key=lambda i:(summary[i]['minimum'],-summary[i]['switches']))
    return {'best_index':best,'winner':summary[best],'alternatives':summary,'records':candidates,
            'baseline_accuracy':dict(zip(baselines,reference.mean(axis=0).tolist(),strict=True))}


def run(args):
    prior = json.loads(args.prior.read_bytes())
    frozen = json.loads(args.calibrated.read_bytes())
    previous = json.loads(args.archive.read_bytes())
    if (frozen['source']!=sha(calibrated.__file__) or previous['implementation']!=sha(paired.__file__)
            or previous['inputs']!={k:sha(getattr(args,k)) for k in ('prior','calibrated')}):
        raise ValueError('Mismatched frozen development inputs')
    data = [read_split(args.data/stage) for stage in ('train','dev')]
    if [d[2] for d in data]!=prior['datasets'][:2]:
        raise ValueError('Use the original SGD train and development revisions')
    train,dev = [d[0] for d in data]
    if {noisy.fingerprint(d) for d in train} & {noisy.fingerprint(d) for d in dev}:
        raise ValueError('A development transcript is present in training')
    hasher,reader,training = fit_reader(train)
    if training!=frozen['training']['reader']:
        raise ValueError('The SGD reader has changed')
    parameter = frozen['arms']['query_likelihood']['parameters']
    floor = prior['floor']['floor']
    train,dev = [list(collect(plans(d,hasher,reader),floor,parameter)) for d in (train,dev)]
    archive = {tuple(r['key']):r for r in previous['records']}
    result = evaluate(train,dev,archive)
    print('development winner',result['winner'],flush=True)
    atomic_json(args.output,{**result,'frames':{'train':len(train),'dev':len(dev)},
                             'sources':{k:sha(getattr(args,k)) for k in ('prior','calibrated','archive')},
                             'implementation':sha(__file__)})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('data','prior','calibrated','archive','output'):
        parser.add_argument('--'+option,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh result file')
    run(args)
