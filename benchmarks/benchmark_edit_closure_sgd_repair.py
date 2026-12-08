"""Factorize one-read utility into other-slot correctness and conditional repair."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import edit_closure_noisy_dialogue as noisy
from . import edit_closure_robust_switch as robust
from .benchmark_edit_closure_robust_sgd import RATE
from .benchmark_edit_closure_sgd_information import information
from .edit_closure_dialogue import control_inputs, fit_reader, read_split, uncertainty
from .edit_closure_policy_portfolio import relative_features


CONTROLS = ('analytic', 'mi', 'ec2', 'learned_control', 'matched_all_labels', 'robust')
RULES = tuple(product((0., .5, 1.), (0., 1.), (.002, .01, .025, .05)))


@dataclass(frozen=True)
class Frame:
    key: tuple
    history: tuple
    inputs: np.ndarray
    legacy: np.ndarray
    basic: np.ndarray
    analytic_gain: np.ndarray
    available_gain: np.ndarray
    policies: dict
    baseline_exact: int
    other_correct: np.ndarray
    slot_delta: np.ndarray
    exact: np.ndarray


def covariates(p):
    scores, _, rankings, decoders = noisy.design(p, RATE)
    peaks = np.asarray([float(v.max()) for v in p.posterior])
    modes = np.asarray([int(v.argmax()) for v in p.posterior])
    log_product = np.log(peaks).sum()
    base_features, local_features, mi, inert = [], [], [], []
    for (slot, (_, prior, keep, writes)), rank, (aware, _) in zip(p.anchors, rankings, decoders, strict=True):
        joint, mass, _, _ = noisy.joint_readout(prior, keep, writes, RATE)
        mi.append(information(joint, mass))
        terminal = joint.sum(axis=0)
        order = np.sort(terminal)
        switches = (aware[2:] != modes[slot])
        inert.append(not switches.any())
        base_features.append((*rank, mi[-1], uncertainty(mass), float(order[-1]-order[-2]),
                              float(order[-1]), float(np.count_nonzero(writes)),
                              float((joint.argmax(axis=1) != terminal.argmax()).dot(mass))))
        mask = np.arange(len(peaks)) != slot
        other = peaks[mask]
        local_features.append((float(other.min()), float(other.mean()), float(log_product-np.log(peaks[slot])),
                               int((modes[mask] <= 1).sum()), modes[slot] <= 1, len(peaks), len(prior),
                               float(switches.mean()), float(np.dot(mass[2:], switches)),
                               float(prior[2:].max()), float(np.sort(p.posterior[slot])[-2])))
    legacy = np.column_stack((scores, base_features))
    basic = np.asarray([control_inputs(x) for x in scores])
    analytic = np.asarray([rank[3] for rank in rankings])
    indices = range(len(rankings))
    policies = {'analytic': max(indices,key=analytic.__getitem__), 'mi': max(indices,key=mi.__getitem__),
                'ec2':max(indices,key=lambda i: rankings[i][2])}
    local = np.column_stack((legacy,local_features))
    public = np.column_stack((local,relative_features(local),local-local[policies['analytic']]))
    return public, legacy, basic, analytic*np.prod(peaks), ~np.asarray(inert), policies, modes, decoders


def supervised(p, modes, decoders):
    base = modes == p.reference
    other, change = [], []
    for (slot, _), (answers, _), true_value in zip(p.anchors,decoders,p.fields,strict=True):
        others = np.arange(len(base)) != slot
        slot_success = noisy.actual_expected((answers == p.reference[slot]).astype(float),true_value,RATE,'iid')
        other.append(bool(base[others].all()))
        change.append(slot_success-int(base[slot]))
    other, change = np.asarray(other), np.asarray(change)
    exact = int(base.all())+other*change
    return int(base.all()),other,change,exact


def build(prefixes, floor):
    for item in prefixes:
        if len(item.anchors) < 2:
            continue
        p = noisy.condition(item,floor)
        x, legacy, control, expected, available, policies, modes, decoders = covariates(p)
        correct, other, delta, actual = supervised(p,modes,decoders)
        _, old_expected, _ = noisy.future_outcomes(p,decoders)
        reference = [noisy.actual_expected(v,f,RATE,'iid') for v,f in zip(old_expected,p.fields,strict=True)]
        if not np.allclose(actual,reference,rtol=0.,atol=1e-12):
            raise ValueError('Factorized labels disagree with the established one-read decoder')
        yield Frame((p.cluster,p.service,p.turn),tuple((i,a[0]) for i,a in p.anchors),x,legacy,control,expected,available,
                    policies,correct,other,delta,actual)


def fit_control(rows, delta):
    target = np.concatenate([r.exact-r.baseline_exact if delta else r.exact for r in rows])
    return noisy.regress(np.concatenate([r.basic for r in rows]),target)


def state(frame, control, matched):
    picks = {**frame.policies, 'learned_control':int(np.clip(control.predict(frame.basic),-1.,1.).argmax()),
             'matched_all_labels':int(matched.predict(frame.basic).argmax())}
    return robust.StateRead(frame.key[0],'relative',frame.legacy,frame.exact,np.zeros(len(frame.exact)),picks,'analytic')


def fit_repair(rows):
    x = np.concatenate([r.inputs for r in rows])
    other = np.concatenate([r.other_correct for r in rows])
    slot = np.concatenate([r.slot_delta for r in rows])
    w = np.concatenate([np.full(len(r.exact),1./len(r.exact)) for r in rows])
    args = {'max_iter':90,'max_leaf_nodes':12,'min_samples_leaf':42,'learning_rate':.067,
            'l2_regularization':1.8,'early_stopping':False,'random_state':279}
    return (HistGradientBoostingRegressor(**args).fit(x,other,sample_weight=w),
            HistGradientBoostingRegressor(**args).fit(x[other],slot[other],sample_weight=w[other]),
            HistGradientBoostingRegressor(**args).fit(x,other*slot,sample_weight=w))


def predictions(rows, fitted):
    x = np.concatenate([r.inputs for r in rows])
    other, conditional, direct = [m.predict(x) for m in fitted]
    result = np.column_stack((np.clip(other,0.,1.)*np.clip(conditional,-1.,1.),np.clip(direct,-1.,1.)))
    return np.split(result,np.cumsum([len(r.exact) for r in rows[:-1]]))


def choose(frame, old, estimates, rule):
    mix, old_fraction, threshold = rule
    gains = mix*estimates[:,0]+(1.-mix)*estimates[:,1]
    gains *= frame.available_gain
    if old_fraction:
        gains = .5*(gains+frame.analytic_gain)
    index = int(gains.argmax())
    return index if gains[index]-gains[old] > threshold else old


def opportunities(rows, choices):
    margins = [r.exact.max()-r.exact[p] for r,p in zip(rows,choices,strict=True)]
    return {'frames':int(sum(v>1e-12 for v in margins)),
            'dialogues':len({r.key[0] for r,v in zip(rows,margins,strict=True) if v>1e-12}),
            'mean_upper':float(np.mean(margins)),
            'all_fields_same':int(sum(np.ptp(r.exact)<=1e-12 for r in rows)),
            'all_fields_wrong':int(sum(r.exact.max()<=1e-12 for r in rows)),
            'multiple_unreadable_misses':sum(not r.other_correct.any() for r in rows)}


def calibrate(training, development, rule):
    panels = np.zeros((len(RULES),len(development),len(CONTROLS)+1))
    decisions = np.zeros((len(RULES),len(development)),dtype=int)
    selections = [None]*len(development)
    group = [r.key[0] for r in development]
    for fold,(fit,held) in enumerate(GroupKFold(n_splits=5).split(development,groups=group),1):
        train = [*training, *(development[j] for j in fit)]
        test = [development[j] for j in held]
        legacy = fit_control([development[j] for j in fit],True)
        generic = fit_control(train,False)
        reference = robust.fit([state(r,legacy,generic) for r in train])
        controls = [state(r,legacy,generic) for r in test]
        frozen = robust.forecasts(controls,reference)
        forecasts = predictions(test,fit_repair(train))
        for j,r,row,est,old in zip(held,test,controls,forecasts,frozen,strict=True):
            anchor = robust.selected(row,old,rule)
            picks = {**row.controls, 'robust':anchor}
            selections[j] = picks
            observed = [r.exact[picks[m]] for m in CONTROLS]
            for k,q in enumerate(RULES):
                selected = choose(r,anchor,est,q)
                decisions[k,j] = selected
                panels[k,j] = np.r_[r.exact[selected]-observed,int(selected != anchor)]
        print('dialogue-held-out fold',fold,len(set(group[i] for i in held)),flush=True)
    summary = []
    for rule,outcome in zip(RULES,panels,strict=True):
        mean = outcome.mean(axis=0).tolist()
        summary.append({'setting': rule,'gain':dict(zip(CONTROLS,mean[:-1],strict=True)),'switch_rate':mean[-1]})
    winner = max(summary,key=lambda row:(min(row['gain'].values()),row['gain']['robust'],-row['switch_rate']))
    ceilings = {m:opportunities(development,[p[m] for p in selections]) for m in CONTROLS}
    base = {m:float(np.mean([r.exact[p[m]] for r,p in zip(development,selections,strict=True)])) for m in CONTROLS}
    selected = decisions[summary.index(winner)]
    records = [{'key':r.key,'history':r.history,'picks':{**votes,'repair':int(q)},'read_values':r.exact.tolist()}
               for r,votes,q in zip(development,selections,selected,strict=True)]
    return winner, summary, ceilings, base, records


def run(args):
    restored = json.loads(args.prior.read_bytes())
    training, _, train_receipt = read_split(args.data/'train')
    validation, _, dev_receipt = read_split(args.data/'dev')
    if [train_receipt,dev_receipt] != restored['datasets'][:2]:
        raise ValueError('The development audit requires the original SGD train and dev archives')
    # Released dialogue numbers are local to each original split.
    reused_ids = {t.cluster for t in training} & {t.cluster for t in validation}
    overlap = {noisy.fingerprint(t) for t in training} & {noisy.fingerprint(t) for t in validation}
    if overlap:
        raise ValueError('Training and validation contain identical complete transcripts')
    hasher, reader, _ = fit_reader(training)
    floor = restored['floor']['floor']
    train = list(build(noisy.collect(training,hasher,reader),floor))
    dev = list(build(noisy.collect(validation,hasher,reader),floor))
    print('one-read decision frames',len(train),len(dev),flush=True)
    winner, sweep, ceilings, base, records = calibrate(train,dev,restored['winner']['setting'])
    accepted = min(winner['gain'].values())>1e-12
    if accepted:
        joblib.dump({'models':fit_repair([*train,*dev]),'setting':winner['setting'],
                     'prior':sha(args.prior)},args.model)
    result = {'development':winner,'report':sweep,'oracle':ceilings,'comparators':base,
              'frames':{'train':len(train),'development':len(dev)},'prior':sha(args.prior),
              'overlap':{'reused_split_local_ids':len(reused_ids),'identical_transcripts':len(overlap)},
              'records':records,
              'model':sha(args.model) if accepted else None,'source':sha(Path(__file__))}
    print('best development rule',winner,flush=True)
    print('robust read opportunity',ceilings['robust'],flush=True)
    atomic_json(args.output,result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','prior','model','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() or args.model.exists():
        parser.error('Use fresh output paths')
    run(args)
