"""Compare response-aware pairwise ranking with matched one-read SGD selectors."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_repair as repair
from . import benchmark_edit_closure_sgd_terminal_calibration as calibrated
from . import edit_closure_noisy_dialogue as noisy
from . import edit_closure_robust_switch as robust
from .edit_closure_dialogue import fit_reader, plans, read_split, uncertainty
from .edit_closure_policy_portfolio import relative_features


BASELINES = (*repair.CONTROLS, 'matched_pointwise')
RULES = tuple(product(('direct','paired'), (0.,.5,1.), (.003,.015,.04), ('controls','all')))


@dataclass(frozen=True)
class Frame:
    old: repair.Frame
    features: np.ndarray


def response_profiles(p):
    """Aggregate all supported hypothetical responses before observing a value."""
    prior_modes = [int(row.argmax()) for row in p.posterior]
    peaks = np.asarray([row.max() for row in p.posterior])
    rows = []
    for slot,(time,prior,keep,writes) in p.anchors:
        joint,mass,aware,_ = noisy.joint_readout(prior,keep,writes,repair.RATE)
        joint,mass,aware = joint[2:],mass[2:],aware[2:]
        conditionals = joint/mass[:,None]
        mode = prior_modes[slot]
        others = np.delete(peaks,slot)
        other_peak = float(others.prod())
        changes = aware!=mode
        confidence = conditionals.max(axis=1)
        second = np.partition(conditionals,-2,axis=1)[:,-2]
        margin = confidence-second
        chosen_votes = np.bincount(aware,weights=mass,minlength=len(prior))
        improvement = confidence-conditionals[:,mode]
        rows.append((float(changes@mass),float(changes.mean()),float(changes@prior[2:]),
                     float(aware.max()>=2),float(chosen_votes.max()),uncertainty(chosen_votes),
                     float(confidence@mass),float(margin@mass),float(np.sqrt(mass@(margin-margin@mass)**2)),
                     float(improvement@mass),float(improvement.max()),float(improvement@mass)*other_peak,
                     float(mass@(aware==np.arange(2,len(prior)))), float(keep),float(others.min()),
                     other_peak,float(time==p.turn)))
    profiles = np.asarray(rows)
    return np.column_stack((profiles,relative_features(profiles)))


def collect(trajectories, floor, parameters):
    for raw in calibrated.prefixes(trajectories,parameters):
        p = noisy.condition(raw,floor)
        before = response_profiles(p)
        r = next(repair.build([raw],floor))
        inert = r.exact[~r.available_gain]
        if len(inert) and np.ptp(inert)>1e-12:
            raise ValueError('Two publicly inert fields return different terminal correctness')
        yield Frame(r,np.column_stack((r.inputs,before)))


def pairs(features, lhs, rhs):
    a,b = features[lhs],features[rhs]
    return np.column_stack((a,b,a-b))


def tree(leafs, seed):
    return HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=leafs,min_samples_leaf=45,
                                        learning_rate=.065,l2_regularization=2.,early_stopping=False,
                                        random_state=seed)


def fit(rows):
    base,relative,direct_y,pair_y,w_base,w_pairs = [],[],[],[],[],[]
    for r in rows:
        y = r.old.exact
        base.append(r.features)
        direct_y.extend(y-y.mean())
        w_base.extend(np.full(len(y),1./len(y)))
        lhs,rhs = np.nonzero(~np.eye(len(y),dtype=bool))
        relative.append(pairs(r.features,lhs,rhs))
        pair_y.extend(y[lhs]-y[rhs])
        w_pairs.extend(np.full(len(lhs),1./len(lhs)))
    pair_y = np.asarray(pair_y)
    rel = np.concatenate(relative)
    direct = tree(12,43).fit(np.concatenate(base),direct_y,sample_weight=w_base)
    # The labels for both approaches are derived from the same per-field exact returns.
    # Reverse the same fitted head to estimate the opposite event at inference.
    direction = tree(12,43).fit(rel,np.maximum(pair_y,0.),sample_weight=w_pairs)
    return direct,direction


def forecasts(rows, anchors, models):
    sizes = [len(r.features) for r in rows]
    split = np.cumsum(sizes[:-1])
    points = np.split(models[0].predict(np.concatenate([r.features for r in rows])),split)
    forward, reverse = [],[]
    for r,anchor in zip(rows,anchors,strict=True):
        indices = np.arange(len(r.features))
        reference = np.full(len(indices),anchor)
        forward.append(pairs(r.features,indices,reference))
        reverse.append(pairs(r.features,reference,indices))
    outcome = [np.split(np.clip(models[1].predict(np.concatenate(matrix)),0.,1.),split)
               for matrix in (forward,reverse)]
    result = []
    for r,i,point,win,loss in zip(rows,anchors,points,*outcome,strict=True):
        gain = point-point[i]
        inert = ~r.old.available_gain if not r.old.available_gain[i] else np.zeros(len(point),dtype=bool)
        inert[i] = True
        gain[inert] = win[inert] = loss[inert] = 0.
        result.append(np.column_stack((gain,win,loss)))
    return result


def choose(anchor, controls, estimates, rule):
    mechanism,risk,threshold,scope = rule
    point,win,loss = estimates.T
    utility = point-risk*loss if mechanism=='direct' else win-(1.+risk)*loss
    candidates = sorted(set(controls.values())) if scope=='controls' else range(len(point))
    best = max(candidates,key=utility.__getitem__)
    return best if utility[best]>threshold else anchor


def develop(train, dev, setting, locked):
    decisions = np.empty((len(dev),len(RULES)),dtype=int)
    records = [None]*len(dev)
    labels = [r.old.key[0] for r in dev]
    for fold,(fit_fold,held) in enumerate(GroupKFold(n_splits=5).split(dev,groups=labels),1):
        development_fit = [dev[i] for i in fit_fold]
        training = [*train,*development_fit]
        held_rows = [dev[i] for i in held]
        legacy = repair.fit_control([r.old for r in development_fit],True)
        generic = repair.fit_control([r.old for r in training],False)
        baseline_train = [repair.state(r.old,legacy,generic) for r in training]
        baseline_held = [repair.state(r.old,legacy,generic) for r in held_rows]
        trained = robust.fit(baseline_train)
        base_choices = [robust.selected(r,estimate,setting)
                        for r,estimate in zip(baseline_held,robust.forecasts(baseline_held,trained),strict=True)]
        estimates = forecasts(held_rows,base_choices,fit(training))
        for index,frame,baselines,anchor,prediction in zip(held,held_rows,baseline_held,base_choices,estimates,strict=True):
            row = frame.old
            reference = locked[row.key]
            np.testing.assert_allclose(row.exact,reference['values'],atol=1e-12,rtol=0.)
            if anchor!=reference['selected']['refit_robust'] or row.history!=tuple(map(tuple,reference['history'])):
                raise ValueError('The frozen same-budget refit is not reproduced')
            points = prediction[:,0]
            controls = {**baselines.controls,'robust':anchor,'matched_pointwise':int(points.argmax())}
            decisions[index] = [choose(anchor,controls,prediction,rule) for rule in RULES]
            records[index] = {'key':row.key,'history':row.history,'values':row.exact.tolist(),'choices':controls,
                              'estimates':prediction.tolist()}
        print('development fold',fold,'held conversations',len({labels[i] for i in held}),flush=True)
    return records,decisions


def report(records, decisions):
    comparators = np.asarray([[r['values'][r['choices'][m]] for m in BASELINES] for r in records])
    scores = np.asarray([[r['values'][i] for i in q] for r,q in zip(records,decisions,strict=True)])
    robust_address = np.asarray([r['choices']['robust'] for r in records])
    observations = []
    for i,rule in enumerate(RULES):
        gain = (scores[:,i,None]-comparators).mean(axis=0)
        observations.append({'rule':rule,'min_gain':float(gain.min()),'accuracy':float(scores[:,i].mean()),
                             'gain':dict(zip(BASELINES,gain.tolist(),strict=True)),
                             'switches':int((decisions[:,i]!=robust_address).sum())})
    index = max(range(len(observations)),key=lambda i:(observations[i]['min_gain'],-observations[i]['switches']))
    for r,choices,best in zip(records,decisions,decisions[:,index],strict=True):
        r['choices']['paired_selection'] = int(best)
        r['grid_choices'] = choices.tolist()
    oracle = np.asarray([max(r['values']) for r in records])
    gaps = oracle-comparators[:,BASELINES.index('robust')]
    return {'winner':observations[index],'grid':observations,'baselines':dict(zip(BASELINES,comparators.mean(axis=0).tolist(),strict=True)),
            'oracle':float(oracle.mean()),'improvable_frames':int((gaps>1e-12).sum()),
            'improvable_dialogues':len({r['key'][0] for r,gap in zip(records,gaps,strict=True) if gap>1e-12})}


def run(args):
    previous = json.loads(args.prior.read_bytes())
    frozen = json.loads(args.calibrated.read_bytes())
    if frozen['inputs']['prior']!=sha(args.prior) or frozen['source']!=sha(calibrated.__file__):
        raise ValueError('The training-only decoder does not match its frozen receipt')
    data = [read_split(args.data/stage) for stage in ('train','dev')]
    if [entry[2] for entry in data]!=previous['datasets'][:2]:
        raise ValueError('Use the original SGD single-service partitions')
    train,dev = [entry[0] for entry in data]
    if {noisy.fingerprint(d) for d in train} & {noisy.fingerprint(d) for d in dev}:
        raise ValueError('A development transcript duplicates a training transcript')
    hasher,reader,text_fit = fit_reader(train)
    if text_fit!=frozen['training']['reader']:
        raise ValueError('Reader fitting no longer agrees with the registered configuration')
    floor = previous['floor']['floor']
    parameters = frozen['arms']['query_likelihood']['parameters']
    train,dev = [list(collect(plans(d,hasher,reader),floor,parameters)) for d in (train,dev)]
    locked = {tuple(r['key']):r for r in frozen['records']['query_likelihood']}
    if len(dev)!=len(locked):
        raise ValueError('The number of eligible development frames changed')
    records,decisions = develop(train,dev,previous['winner']['setting'],locked)
    result = report(records,decisions)
    print('paired selection development',result['winner'],'baselines',result['baselines'],flush=True)
    atomic_json(args.output,{'inputs':{key:sha(getattr(args,key)) for key in ('prior','calibrated')},
                             'implementation':sha(__file__),'frames':{'train':len(train),'development':len(dev)},
                             **result,'records':records})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','prior','calibrated','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output file')
    run(args)
