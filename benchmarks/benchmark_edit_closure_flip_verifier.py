"""Separate the probability of an exact-state flip from its direction."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_alias_augmentation as views
from . import benchmark_edit_closure_binding_diversity as diversity
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_binding_train_witness as training
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_read_value as old


def flip_targets(change):
    """Recover fix and break probabilities from weighted net gain and harm."""
    net,harm = change[:,:2].T
    fix = net+harm
    if min(fix.min(),harm.min()) < -1e-10 or (fix+harm).max() > 1.+1e-10:
        raise ValueError('Disjoint exact-state transitions must have probability at most one')
    fix = np.clip(fix,0.,1.)
    flip = np.clip(fix+harm,0.,1.)
    direction = np.divide(fix,flip,out=np.zeros_like(fix),where=flip>0.)
    return flip,direction


def compose(flip,direction):
    flip = np.clip(flip,0.,1.)
    direction = np.clip(direction,0.,1.)
    return flip*(2.*direction-1.),flip*(1.-direction)


def fit(options):
    scenarios = [r for _,frame in options for r in frame if len(r[2])]
    features = np.concatenate([r[2] for r in scenarios])
    target = np.concatenate([r[3]/r[0] for r in scenarios])
    weight = np.concatenate([np.full(len(r[2]),r[0]/len(r[2])) for r in scenarios])
    flip,direction = flip_targets(target)
    active = flip>1e-12
    if not np.any(active):
        raise ValueError('The training set contains no exact-state transitions')
    model = HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=10,min_samples_leaf=38,learning_rate=.075,
                                          l2_regularization=2.,early_stopping=False,random_state=997)
    flip_model = model.fit(features,flip,sample_weight=weight)
    direction_model = HistGradientBoostingRegressor(**model.get_params()).fit(
        features[active],direction[active],sample_weight=weight[active]*flip[active])
    return flip_model,direction_model


def score_rule(gain,harm,copy,rule):
    risk,benefit,threshold = rule
    utility = np.where(copy>=-.035,gain-risk*np.maximum(harm,0.)+benefit*copy,-np.inf)
    # The frozen answer is always available with zero predicted change.
    choice = int(utility.argmax())
    return choice if utility[choice]>threshold else None


def evaluate(held,direct,transition):
    rows = []
    for frame,options in held:
        sums = {name:np.zeros((len(review.RULES),2)) for name in ('direct','transition')}
        opportunity = np.zeros(3)
        for _,_,features,changes,_ in options:
            if not len(features):
                continue
            g,h,copy = (head.predict(features) for head in direct)
            gain,harm = compose(*(head.predict(features) for head in transition))
            for name,head in (('direct',(g,h)),('transition',(gain,harm))):
                for i,rule in enumerate(review.RULES):
                    j = score_rule(*head,copy,rule)
                    if j is not None:
                        sums[name][i] += changes[j,[0,2]]
            # Diagnostic only. These ceilings select using actual development rewards.
            exact,_,source = changes.T
            opportunity += (max(0.,float(exact.max())),max(0.,float(source.max())),
                            max(0.,float(exact[source>=-1e-12].max(initial=0.))))
        covered = any(o[4] for o in options)
        row = {'key':frame.key,'endpoints':frame.endpoints,'section':frame.section,
               'original':np.sum([o[1] for o in options],axis=0).tolist(),'read':frame.scenarios[0].field,
               'opportunity':opportunity.tolist()}
        for name,value in sums.items():
            row[name] = {'changes':value.tolist(),'covered':covered}
        rows.append(row)
    return rows


def prepare(paths):
    project = views.projection(paths)
    masked,_ = views.binding_rows(paths,project)
    original,fit_features = witness.evidence(list(training.fitting_rows(paths)),
                                             {d['dialogue_id']:d for d in old.read_split(paths.data,'train')[0]})
    alias,alias_features = witness.evidence([row for _,row in masked],{d['dialogue_id']:d for d in project[3]})
    paired = [(source,updated) for (source,_),updated in zip(masked,alias,strict=True)]
    fit_rows,fit_features,replaced = views.with_replacements(original,fit_features,paired,alias_features)
    raw_dev = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    dev_rows,dev_features = witness.evidence(list(join.compile_rows(paths)),raw_dev)
    fit_ids = {row.key[0].split(':',1)[1] for row,_ in fit_rows}
    dev_ids = {row.key[0].split(':',1)[1] for row,_ in dev_rows}
    if fit_ids&dev_ids:
        raise ValueError('Training and development dialogue sources overlap')
    return fit_rows,fit_features,dev_rows,dev_features,replaced


def run(paths):
    baseline = json.loads(paths.baseline.read_bytes())
    anchor = json.loads(paths.review.read_bytes())
    if (baseline['implementation']!=sha(views.__file__) or baseline['inputs']['review']!=sha(paths.review)
            or baseline['inputs']['reference']!=sha(paths.reference)):
        raise ValueError('The ranked candidates and frozen comparison must match the original experiment')
    fit_rows,fit_features,dev,dev_features,replaced = prepare(paths)
    if (len(fit_rows)!=baseline['original_frames'] or
            json.loads(json.dumps(replaced))!=baseline['matched_replacements']):
        raise ValueError('The original training frames and alternate views must match')
    inner = []
    groups = [row.key[0] for row,_ in fit_rows]
    for i,(fit_ix,hold_ix) in enumerate(GroupKFold(n_splits=3).split(fit_rows,groups=groups),1):
        candidate_ranker = join.fit([fit_rows[j] for j in fit_ix])
        inner.extend(witness.offers([fit_rows[j] for j in hold_ix],candidate_ranker,fit_features,True))
        print('dialogue-grouped training fold',i,len(hold_ix),flush=True)
    direct,transition = review.fit_verifier(inner),fit(inner)
    held = witness.offers(dev,join.fit(fit_rows),dev_features,True)
    records = evaluate(held,direct,transition)
    original = {tuple(r['key']):r for r in baseline['records']}
    if len(records)!=len(original) or set(original)!={r['key'] for r in records}:
        raise ValueError('The development frame set changed')
    for r in records:
        anchor_row = original[r['key']]
        if (r['direct']!=anchor_row['paired_alias'] or r['original']!=anchor_row['original']
                or r['section']!=anchor_row['section'] or r['endpoints']!=anchor_row['endpoints']):
            raise ValueError(f'The direct control does not reproduce the archived result in {r["key"]}')
    arms = diversity.summarize(records,anchor,('direct','transition'))
    print('best transition rules by worst development delta', {k:v['best'] for k,v in arms.items()},flush=True)
    atomic_json(paths.output,{'arms':arms,'records':records,'training_frames':len(fit_rows),'replaced_views':len(replaced),
                              'baseline':sha(paths.baseline),'reference':sha(paths.reference),
                              'implementation':sha(__file__)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','review','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
