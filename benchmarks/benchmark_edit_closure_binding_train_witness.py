"""Fit chronological closure scoring on the original single-read training archive."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_diversity as diversity
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_open_update as expanded
from . import benchmark_edit_closure_read_value as old
from .benchmark_edit_closure_copy_rank import other_queries
from .benchmark_edit_closure_lineage import SUPPORT
from .edit_closure_open_spans import field_text_hints, predict_spans, visible_prefix
from .edit_closure_open_update import OpenUpdate, query_features
from .edit_closure_state_correction import StateCorrection
from .edit_closure_venue_evidence import VenueEvidence, score


ARMS = ('review_witness','rank_and_review_witness')


def fitting_rows(paths):
    parser,earlier,_,frozen = expanded.models(paths.artifact)
    records = joblib.load(paths.reference)
    if records['identity']['base']!=old.freeze_identity(paths):
        raise ValueError('The original training read receipt changed')
    saved = {r['key']:r for r in records['rows']['train']}
    vectorizer = joblib.load(paths.reader)['vectorizer']
    venues = joblib.load(paths.venues)
    if venues['receipt']['checkpoint']!=parser['weight_sha'] or venues['receipt']['span_model']!=sha(paths.spans):
        raise ValueError('Use the original frozen text components')
    span_model = joblib.load(paths.spans)
    opener = joblib.load(paths.open_model)
    guard = joblib.load(paths.guard)
    state_model = joblib.load(paths.prior)
    venue = VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    for _,section,raw,frames in old.partitions(paths,'train',parser,frozen,vectorizer):
        raw_by_key = {r['dialogue_id']:r for r in raw}
        cfg = frozen['configuration'][section]['decoder']
        for f in frames:
            c = f.case
            reference = saved.pop((c.dialogue,c.turn))
            prefix = visible_prefix(raw_by_key[c.dialogue],c.turn)
            spans = predict_spans(span_model,prefix)
            typed = score(venue,venues['models'],prefix)
            hints = field_text_hints(prefix,c.fields,spans)
            options = {m:c.fields.index(h) for m,h in other_queries(f.rank).items()}
            older = [old.complete.features(f,q,parser,earlier,cfg,False) for q in c.fields]
            chosen = frozen['select'].choose(older,options)
            if chosen!=reference['controls']['frozen'] or reference['fields']!=tuple(c.fields):
                raise ValueError('The training read budget, timing or chosen address changed')
            field = c.fields[chosen]
            inputs = np.column_stack((query_features(f,c.fields,spans,hints,False),older,frozen['select'].scores(older)))
            update = OpenUpdate(StateCorrection(f,field,parser,earlier,cfg,SUPPORT,False),state_model,spans,hints)
            compiled = join.record(f,update,opener,guard,field,inputs[chosen],typed,spans,section)
            scores = np.sum([join.values(r,(0,)*5,c.sources) for r in compiled.scenarios],axis=0)
            np.testing.assert_allclose(scores,reference['returns'][chosen,0],rtol=0.,atol=1e-12)
            yield compiled,c.sources
        print('frozen historical read training frames',len(frames),flush=True)
    if saved:
        raise ValueError('Missing labelled one-read training frames')


def learn(training, dev, fit_table, score_table):
    ids = [r.key[0] for r,_ in training]
    inner = []
    for i,(a,b) in enumerate(GroupKFold(n_splits=3).split(training,groups=ids),1):
        model = join.fit([training[j] for j in a])
        inner.extend(witness.offers([training[j] for j in b],model,fit_table,True))
        print('training-only candidate fold',i,len(b),'held frames',flush=True)
    gate = review.fit_verifier(inner)
    return witness.offers(dev,join.fit(training),score_table,True),gate


def evaluate(held,gate):
    records = []
    for frame,options in held:
        delta = np.zeros((len(review.RULES),2))
        for _,_,features,changes,_ in options:
            if not len(features):
                continue
            gain,harm,source = (m.predict(features) for m in gate)
            for k,(risk,benefit,threshold) in enumerate(review.RULES):
                utility = np.where(source>=-.035,gain-risk*np.maximum(harm,0.)+benefit*source,-np.inf)
                q = int(utility.argmax())
                if utility[q]>threshold:
                    delta[k] += changes[q,[0,2]]
        records.append({'key':frame.key,'endpoints':frame.endpoints,'section':frame.section,
                        'original':np.sum([r[1] for r in options],axis=0).tolist(),
                        'train_only':{'changes':delta.tolist(),'covered':any(o[4] for o in options)}})
    return records


def run(args):
    result = json.loads(args.development.read_bytes())
    previous = json.loads(args.review.read_bytes())
    if (result['source']!=sha(witness.__file__) or previous['source']!=sha(review.__file__)
            or previous['binding_source']!=sha(join.__file__) or result['inputs']['reference']!=sha(args.reference)):
        raise ValueError('The original trained reader and chronological controls must remain fixed')
    fit_raw = {d['dialogue_id']:d for d in old.read_split(args.data,'train')[0]}
    score_raw = {d['dialogue_id']:d for d in (*old.read_split(args.data,'val')[0],*old.masked_development(args.data)[0])}
    # The alias prefix may share a development source, but never a training dialogue identifier.
    shared = {i.split(':',1)[-1] for i in fit_raw}&{i.split(':',1)[-1] for i in score_raw}
    if shared:
        raise ValueError('The original training and development archive share dialogue identifiers')
    training,fit_table = witness.evidence(list(fitting_rows(args)),fit_raw)
    development,score_table = witness.evidence(list(join.compile_rows(args)),score_raw)
    part,gate = learn(training,development,fit_table,score_table)
    rows = evaluate(part,gate)
    summaries = diversity.summarize(rows,previous,('train_only',))
    print('training-only chronology against frozen decoder',summaries['train_only']['best'],flush=True)
    atomic_json(args.output,{'arms':summaries,'records':rows,'fit_frames':len(training),
                             'inputs':{k:sha(getattr(args,k)) for k in ('development','review','reference')},
                             'implementation':sha(__file__)})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model',
                 'venues','reference','review','development','output'):
        p.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh development result')
    run(args)
