"""Emphasize disagreement with the frozen name scorer under matched supervision."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_json,sha
from . import benchmark_edit_closure_venue_support as support


ARMS = ('plain','focus_8','focus_32','focus_public')
STRENGTHS = (0.,8.,32.,32.)
LATEST_NAME = support.BASE_WIDTH+17+2
LATEST_PAID = support.BASE_WIDTH+17+4


def factors(score,strength):
    score = np.clip(score,0.,1.)
    return 1.+strength*(1.-score)**2,1.+strength*score**2


def restore(probability,positive_weight,negative_weight):
    """Invert the class-conditional sampling weights at a fixed feature vector."""
    value = probability*negative_weight
    return value/(value+(1.-probability)*positive_weight)


def has_public_address(x):
    """Use the visible latest-field and paid-address columns from support.design."""
    return (x[:,LATEST_NAME]>0.)&(x[:,LATEST_PAID]==0.)


@dataclass(frozen=True)
class Focused:
    model: object
    strength: float
    public_only: bool

    def predict(self,x):
        weighted = self.model.predict_proba(x)[:,1]
        strength = self.strength*has_public_address(x) if self.public_only else self.strength
        positive,negative = factors(x[:,3],strength)
        return restore(weighted,positive,negative)


def fit(frames):
    x = np.concatenate([data for *_,data,_ in frames])
    y = np.concatenate([labels for *_,labels in frames])
    weights = np.concatenate([np.full(len(labels),1./len(labels)) for *_,labels in frames])
    models,stats = {},{}
    legal = has_public_address(x)
    hard = y&(x[:,3]<.45)
    for arm,strength in zip(ARMS,STRENGTHS,strict=True):
        local = arm=='focus_public'
        positive,negative = factors(x[:,3],strength*legal if local else strength)
        sample = weights*np.where(y,positive,negative)
        sample *= weights.sum()/sample.sum()
        model = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=25,learning_rate=.07,
                                               l2_regularization=2.,early_stopping=False,random_state=3817)
        model.fit(x,y,sample_weight=sample)
        models[arm] = Focused(model,strength,local)
        stats[arm] = [float(sample[hard].sum()),float(sample[(~y)&(x[:,3]>.55)].sum()),float(sample[hard&legal].sum())]
    return models,len(y),int(y.sum()),stats


def evaluate(frames,models):
    records = []
    for frame,paid,cases,keys,x,_ in frames:
        forecasts = {name:dict(zip(keys,map(float,model.predict(x)),strict=True)) for name,model in models.items()}
        outcomes = {a:np.zeros((2,len(support.RULES))) for a in ARMS}
        parents = np.zeros((2,2))
        ceiling = np.zeros(2)
        preferred = {arm:np.zeros(2,dtype=bool) for arm in ARMS}
        for _,arms in cases:
            for p,(base,options) in enumerate(arms):
                parents[p] += base
                paths,targets = zip(*options,strict=True)
                ceiling[p] += max(targets)
                fixes = [edit for edit,gain in options if gain>.49]
                for arm,prob in forecasts.items():
                    preferred[arm][p] |= any(all(prob[d,b]>prob[d,a] for d,a,b in patch) for patch in fixes)
                    for i,setting in enumerate(support.RULES):
                        idx = support.select(paths,prob,setting)
                        outcomes[arm][p,i] += targets[idx]
        r = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':paid,
             'original':np.sum([score for score,_ in cases],axis=0).tolist(),'parent_changes':parents.tolist(),
             'oracle':ceiling.tolist(),'preferred':{arm:v.tolist() for arm,v in preferred.items()}}
        r.update({a:v.tolist() for a,v in outcomes.items()})
        records.append(r)
    return records


def run(paths):
    frozen = json.loads(paths.baseline.read_bytes())
    if (frozen['implementation']!=sha(support.__file__) or frozen['reference']!=sha(paths.reference)
            or frozen['venue_model']!=sha(paths.venues)):
        raise ValueError('The name labels and candidate coverage must match the archived control')
    text = support.repair.text
    parser,*_ = text.expanded.models(paths.artifact)
    extractor = text.VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    heads = joblib.load(paths.venues)['models']
    receipts = joblib.load(paths.reference)['rows']
    old = text.old
    train = {d['dialogue_id']:d for d in old.read_split(paths.data,'train')[0]}
    dev = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    if {key.split(':',1)[1] for key in train}&{key.split(':',1)[1] for key in dev}:
        raise ValueError('Original training and development sources overlap')
    saved = {r['key']:r for r in receipts['train']}
    training = list(support.prepare(support.repair.fitting.fitting_rows(paths),train,saved,extractor,heads))
    if len(training)!=frozen['training_frames'] or {frame.key for frame,*_ in training}!=saved.keys():
        raise ValueError('The original training frames changed')
    models,n,positives,stats = fit(training)
    if n!=frozen['training_names'] or positives!=frozen['training_positive']:
        raise ValueError('Only the training weights may change')
    print('matched labeled names',n,'correct',positives,'hard positive/negative weight',stats,flush=True)
    dev_frames = support.prepare(support.repair.join.compile_rows(paths),dev,{r['key']:r for r in receipts['val']},extractor,heads)
    records = evaluate(dev_frames,models)
    archived = {tuple(r['key']):r for r in frozen['records']}
    if len(records)!=len(archived) or {r['key'] for r in records}!=archived.keys():
        raise ValueError('The development frame set changed')
    for r in records:
        before = archived[r['key']]
        if (r['plain']!=before['public_history'] or r['oracle']!=before['oracle']
                or list(r['read'])!=before['read'] or r['parent_changes']!=before['parent_changes']):
            raise ValueError(f'The matched unweighted scorer changed in {r["key"]}')
    atomic_json(paths.output,{'arms':ARMS,'rules':support.RULES,'records':records,'hard_mass':stats,
                              'training_frames':len(training),'training_names':n,'training_positive':positives,
                              'reference':sha(paths.reference),'baseline':sha(paths.baseline),'venue_model':sha(paths.venues),
                              'implementation':sha(__file__)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    paths = cli.parse_args()
    if paths.output.exists():
        cli.error('Use a fresh output path')
    run(paths)
