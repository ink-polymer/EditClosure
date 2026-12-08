"""Train a name-support scorer on genuine held-dialogue upstream errors."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json,sha
from . import benchmark_edit_closure_venue_hard_names as hard_names
from . import benchmark_edit_closure_venue_support as support
from .edit_closure_entities import NULLS,release_values
from .edit_closure_open_spans import visible_prefix
from .edit_closure_venue_evidence import VenueEvidence,fit as fit_venues


ARMS = ('in_sample','out_of_fold')


def vocabulary(dialogues,eligible):
    """Build the upstream lexicon from labels on the fold's permitted frames only."""
    counts = [Counter() for _ in range(3)]
    names = set()
    for d in dialogues:
        stamps = eligible[d['dialogue_id']]
        for turn in d['turns']:
            if int(turn['turn_id']) not in stamps:
                continue
            values = release_values(turn)
            for i,s in enumerate(values):
                names.update(s-NULLS)
                if i<3:
                    counts[i].update(s-NULLS)
    return VenueEvidence(names,counts)


def score_columns(keys,names,predictions):
    """Compute new prior and competitor columns without changing candidate identities."""
    tables = [dict(zip(names,map(float,row),strict=True)) for row in predictions]
    result = []
    for d,name in keys:
        p = tables[d].get(name,0.)
        best_other = max((s for k,s in tables[d].items() if k!=name),default=0.)
        result.append((p,p-best_other))
    return np.asarray(result)


def with_upstream(row,raw,extractor,heads):
    frame,paid,cases,keys,saved,labels = row
    dialogue,stamp = frame.key
    names,matrix = extractor.features(visible_prefix(raw[dialogue],stamp))
    scores = score_columns(keys,names,[model.predict_proba(matrix)[:,1] for model in heads])
    features = saved.copy()
    features[:,3:5] = scores
    return frame,paid,cases,keys,features,labels


def source(dialogue):
    return dialogue.split(':',1)[1]


def upstream_frames(rows,raw):
    groups = [source(frame.key[0]) for frame,*_ in rows]
    cached = [None]*len(rows)
    log = []
    for a,b in GroupKFold(n_splits=5).split(rows,groups=groups):
        eligible = defaultdict(set)
        for i in a:
            key,turn = rows[i][0].key
            eligible[key].add(turn)
        seen = {groups[i] for i in a}
        held = {groups[i] for i in b}
        if seen&held or any(cached[i] is not None for i in b):
            raise ValueError('A training dialogue reused an upstream score')
        dialogues = [raw[key] for key in sorted(eligible)]
        extractor = vocabulary(dialogues,eligible)
        heads,_ = fit_venues(extractor,dialogues,eligible)
        for i in b:
            cached[i] = with_upstream(rows[i],raw,extractor,heads)
        log.append({'fit_sources':sorted(seen),'held_sources':sorted(held),'fit_frames':len(a),'held_frames':len(b)})
        print('verified training fold',len(log),'fit frames',len(a),'held frames',len(b),flush=True)
    if any(r is None for r in cached):
        raise ValueError('A training frame is missing an upstream prediction')
    eligible = defaultdict(set)
    for frame,*_ in rows:
        key,turn = frame.key
        eligible[key].add(turn)
    dialogues = [raw[key] for key in sorted(eligible)]
    extractor = vocabulary(dialogues,eligible)
    heads,stats = fit_venues(extractor,dialogues,eligible)
    return cached,extractor,heads,log,stats


def low_correct(training):
    return sum(int(np.sum(y&(x[:,3]<.45))) for *_,x,y in training)


def run(paths):
    base = json.loads(paths.baseline.read_bytes())
    old_support = json.loads(paths.support_result.read_bytes())
    if (base['implementation']!=sha(hard_names.__file__) or base['reference']!=sha(paths.reference)
            or base['baseline']!=sha(paths.support_result) or base['venue_model']!=sha(paths.venues)):
        raise ValueError('Use the archived supervised candidate controls')
    text = support.repair.text
    parser,*_ = text.expanded.models(paths.artifact)
    original = VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    saved = joblib.load(paths.reference)['rows']
    train_raw = {d['dialogue_id']:d for d in text.old.read_split(paths.data,'train')[0]}
    dev_raw = {d['dialogue_id']:d for d in (*text.old.read_split(paths.data,'val')[0],*text.old.masked_development(paths.data)[0])}
    if {source(key) for key in train_raw}&{source(key) for key in dev_raw}:
        raise ValueError('Train and development dialogue sources overlap')
    receipts = {r['key']:r for r in saved['train']}
    training = list(support.prepare(support.repair.fitting.fitting_rows(paths),train_raw,receipts,original,rankers))
    if len(training)!=base['training_frames'] or {frame.key for frame,*_ in training}!=receipts.keys():
        raise ValueError('The original supervised frames changed')
    folded,extractor,heads,folds,upstream = upstream_frames(training,train_raw)
    inside = [with_upstream(row,train_raw,extractor,heads) for row in training]
    origin_stats = [low_correct(rows) for rows in (training,inside,folded)]
    model_in,n,yp = support.fit(inside)
    model_out,n2,yp2 = support.fit(folded)
    if n!=n2 or yp!=yp2 or n!=base['training_names'] or yp!=base['training_positive']:
        raise ValueError('The compared methods must train on exactly the same name labels')
    print('matched unique names',n,'positive',yp,'low-score positives for frozen / in-sample / out-of-fold',origin_stats,flush=True)
    dev = support.prepare(support.repair.join.compile_rows(paths),dev_raw,{r['key']:r for r in saved['val']},original,rankers)
    evaluation = (with_upstream(row,dev_raw,extractor,heads) for row in dev)
    records = support.evaluate(evaluation,{'frozen_score':model_in['public_history'],'public_history':model_out['public_history']})
    archived = {tuple(r['key']):r for r in base['records']}
    support_archive = {tuple(r['key']):r for r in old_support['records']}
    if len(records)!=len(archived) or {r['key'] for r in records}!=archived.keys() or archived.keys()!=support_archive.keys():
        raise ValueError('Unexpected development frame set')
    for r in records:
        known = archived[r['key']]
        if any(r[n]!=known[n] for n in ('section','endpoints','original','parent_changes','oracle')) or list(r['read'])!=known['read']:
            raise ValueError('Candidate, state or query budget changed')
        for final,old in zip(ARMS,('frozen_score','public_history'),strict=True):
            r[final] = r.pop(old)
            for metric in ('admitted_clean_fix','preferred_clean_fix'):
                r[metric][final] = r[metric].pop(old)
    atomic_json(paths.output,{'arms':ARMS,'rules':support.RULES,'records':records,'folds':folds,'upstream':upstream,
                              'low_positive_counts':origin_stats,'training_frames':len(training),'training_names':n,
                              'training_positive':yp,'implementation':sha(__file__),'baseline':sha(paths.baseline),
                              'support':sha(paths.support_result),'reference':sha(paths.reference),'venue_model':sha(paths.venues)})
    print('matched cross-fitted and in-sample score features on',len(records),'development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','support_result','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
