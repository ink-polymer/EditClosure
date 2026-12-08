"""Calibrate analytic read overrides using the same SGD decoder for every method."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import edit_closure_noisy_dialogue as noisy
from .benchmark_edit_closure_sgd_information import check_original, information
from .edit_closure_dialogue import control_inputs, fit_reader, read_split, uncertainty
from .edit_closure_robust_switch import StateRead, calibrate, forecasts, selected


RATE = .25
METHODS = ('analytic', 'mi', 'ec2', 'learned_control', 'matched_all_labels')


@dataclass(frozen=True)
class Frame:
    key: tuple
    matrix: np.ndarray
    basic: np.ndarray
    choices: dict
    values: np.ndarray
    history: tuple


def receipts(dialogues, hasher, reader, floor, legacy):
    for item in noisy.collect(dialogues, hasher, reader):
        if len(item.anchors) < 2:
            continue
        p = noisy.condition(item, floor)
        score, _, ranks, decoding = noisy.design(p, RATE)
        basic = np.asarray([control_inputs(x) for x in score])
        mis, extra = [], []
        for (_, (_, prior, keep, writes)), rank in zip(p.anchors, ranks, strict=True):
            joint, masses, _, _ = noisy.joint_readout(prior, keep, writes, RATE)
            mi = information(joint, masses)
            mis.append(mi)
            mass = joint.sum(axis=0)
            ordered = np.sort(mass)
            extra.append((*rank, mi, uncertainty(masses), float(ordered[-1]-ordered[-2]),
                          float(ordered[-1]), float(np.count_nonzero(writes)),
                          float((joint.argmax(axis=1) != mass.argmax()).dot(masses))))
        _, aware, _ = noisy.future_outcomes(p, decoding)
        observed = np.asarray([noisy.actual_expected(q, v, RATE, 'iid') for q,v in zip(aware,p.fields,strict=True)])
        indices = range(len(ranks))
        controls = {'analytic': max(indices, key=lambda i:ranks[i][3]), 'mi': max(indices, key=mis.__getitem__),
                    'ec2': max(indices,key=lambda i:ranks[i][2]),
                    'learned_control': int(np.clip(legacy.predict(basic),-1.,1.).argmax())}
        yield Frame((p.cluster,p.service,p.turn), np.column_stack((score, extra)), basic, controls, observed,
                    tuple((slot, meta[0]) for slot, meta in p.anchors))


def fit_control(rows):
    return noisy.regress(np.concatenate([r.basic for r in rows]), np.concatenate([r.values for r in rows]))


def state(r, matched, section='relative'):
    votes = {**r.choices, 'matched_all_labels': int(matched.predict(r.basic).argmax())}
    return StateRead(r.key[0], section, r.matrix, r.values, np.zeros(len(r.values)), votes, 'analytic')


def audit(rows, legacy):
    common = [{'dialogue': r['dialogue'], 'service': r['service'], 'turn': r['turn'], 'chosen': r['selected'],
               'expected': r['expected']} for r in rows]
    check_original(common, legacy)
    originals = {(r['dialogue'], r['service'], r['turn']):r for r in legacy}
    for r in common:
        before = originals[r['dialogue'],r['service'],r['turn']]
        if r['chosen']['mi'] != before['chosen']['mi'] or r['expected']['mi'] != before['expected']['mi']:
            raise ValueError('MI no longer matches the frozen baseline')
    if any(len(r['history']) < 2 or any(q not in range(len(r['history'])) for q in r['selected'].values())
           or any(t > r['turn'] for _,t in r['history']) for r in rows):
        raise ValueError('A declared selector did not choose one available history field')


def run(paths):
    original = json.loads(paths.previous.read_bytes())
    previous = original['results']['0.25']['records']['official']
    training, _, train_stamp = read_split(paths.data/'train')
    validation, _, dev_stamp = read_split(paths.data/'dev')
    official, _, test_stamp = read_split(paths.data/'test', multi=True)
    reserve, _, reserve_stamp = read_split(paths.data/'train', multi=True)
    excluded = set(sorted({d.cluster for d in reserve},
                          key=lambda k:(noisy.hash_rng('audit-dialogues',8392,k).random(),k))[:2400])
    used = {d.cluster for d in (*training,*validation,*official)} | excluded
    known = {noisy.fingerprint(d) for d in (*training,*validation,*official,
                                           *(d for d in reserve if d.cluster in excluded))}
    reserve = [d for d in reserve if d.cluster not in used and noisy.fingerprint(d) not in known]
    if (paths.data/'REVISION').read_text().strip() != original['revision']:
        raise ValueError('Use the original SGD release')
    hasher, reader, _ = fit_reader(training)
    val = noisy.collect(validation, hasher, reader)
    floor, floor_receipt = noisy.fit_floor(val)
    _, legacy, _ = noisy.fit([noisy.condition(p, floor) for p in val], RATE)
    train = list(receipts(training, hasher, reader, floor, legacy))
    dev = list(receipts(validation, hasher, reader, floor, legacy))
    print('SGD labelled decision frames', len(train), len(dev), flush=True)
    control = fit_control(train)
    # The comparison against a learned model uses validation predictions that exclude
    # the frame's original dialogue. The main selector sees the same return labels.
    anchors = [None]*len(dev)
    for a, b in GroupKFold(n_splits=5).split(dev, groups=[r.key[0] for r in dev]):
        model = fit_control([*train, *(dev[i] for i in a)])
        for i in b:
            anchors[i] = state(dev[i], model)
    model, alternatives = calibrate([state(r, control) for r in train], anchors)
    matched = fit_control([*train,*dev])
    provenance = {'sources': {p.name:sha(p) for p in (Path(__file__), Path(__file__).with_name('edit_closure_robust_switch.py'))},
                  'previous': sha(paths.previous), 'datasets': [train_stamp,dev_stamp,test_stamp,reserve_stamp],
                  'floor': floor_receipt, 'frames': {'training':len(train),'dev':len(dev)}}
    joblib.dump({**model, 'matched':matched, 'provenance':provenance},paths.model)
    atomic_json(paths.development, {'winner':model['winner'],'alternatives':alternatives,'model':sha(paths.model),**provenance})
    records = {}
    for label, dialogues in (('official',official),('unused_multi_service',reserve)):
        samples = list(receipts(dialogues,hasher,reader,floor,legacy))
        test = [state(f,matched) for f in samples]
        limits = forecasts(test,model['models'])
        rows = []
        for r,t,x in zip(samples,test,limits,strict=True):
            index = selected(t,x,model['winner']['setting'])
            selections = {**t.controls,'replan':index}
            d,s,turn = r.key
            rows.append({'dialogue':d,'service':s,'turn':turn,'history':r.history,
                         'selected':selections,'expected':{m:float(r.values[q]) for m,q in selections.items()}})
        if label == 'official':
            audit(rows,previous)
        records[label] = rows
        print(label,len(rows),{m:float(np.mean([r['expected'][m] for r in rows])) for m in ('replan',*METHODS)},flush=True)
    atomic_json(paths.output, {'records':records,'model':sha(paths.model),**provenance})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','previous','model','development','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    paths = cli.parse_args()
    if any(p.exists() for p in (paths.model, paths.development, paths.output)):
        cli.error('Use a fresh output directory')
    run(paths)
