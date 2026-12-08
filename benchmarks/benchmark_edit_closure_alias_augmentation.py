"""Replace a subset of labelled CrossWOZ training views with paired alias-masked text."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_diversity as diversity
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_binding_train_witness as training
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_open_update as expanded
from . import benchmark_edit_closure_read_value as old
from .benchmark_edit_closure_lineage import SUPPORT
from .edit_closure_crosswoz import ARCHIVES, to_dialogue
from .edit_closure_entities import TAXI
from .edit_closure_open_spans import field_text_hints, predict_spans, visible_prefix
from .edit_closure_open_update import OpenUpdate, query_features
from .edit_closure_source_cohort import past_taxi_prefixes, read_archive
from .edit_closure_state_correction import StateCorrection
from .edit_closure_venue_evidence import VenueEvidence, score


def aliases(released,fields):
    """Generate text-only alternate views of existing, labelled training prefixes."""
    raw,acts,cues,ids = [],{},{},{}
    for identity,source in sorted(released.items()):
        original,actions = to_dialogue(identity,source)
        key = original['dialogue_id']
        frames = fields.get(key)
        if not frames:
            continue
        visible,candidates = past_taxi_prefixes(original,actions,source['messages'])
        eligible = frames.keys() & candidates.keys()
        if not eligible:
            continue
        changed = [int(t['turn_id']) for t in original['turns'] if TAXI.search(t['utterance'])]
        eligible = {t for t in eligible if any(s < t or (s == t and original['turns'][s]['speaker']=='USER') for s in changed)}
        if not eligible:
            continue
        for turn in original['turns']:
            turn['utterance'] = TAXI.sub('car',turn['utterance'])
        alias = f'alias-train:{identity}'
        original['dialogue_id'] = alias
        raw.append(original)
        acts[alias],cues[alias] = actions,visible
        ids[alias] = {t:(key,frames[t]) for t in sorted(eligible)}
    return raw,acts,cues,ids


def chosen_fields(paths):
    original = joblib.load(paths.reference)
    if original['identity']['base']!=old.freeze_identity(paths):
        raise ValueError('Use the registered single-read training receipt')
    fields = {}
    for row in original['rows']['train']:
        identity,stamp = row['key']
        fields.setdefault(identity,{})[stamp] = row['fields'][row['controls']['frozen']]
    return fields


def projection(paths):
    parser,previous,_,frozen = expanded.models(paths.artifact)
    reader = joblib.load(paths.reader)['vectorizer']
    released = read_archive(paths.data/'train.json.zip','train.json',ARCHIVES['train'])
    raw,acts,cues,ids = aliases(released,chosen_fields(paths))
    print('preselected masked training dialogues',len(raw),'paired training prefixes',sum(map(len,ids.values())),flush=True)
    parsed,x,digest = old.complete.projection(raw,acts,reader,paths.weights,paths.cache/'paired-train',parser,cues)
    return parser,previous,frozen,raw,ids,parsed,x,released,digest


def binding_rows(paths, project):
    parser,previous,frozen,raw,ids,parsed,x,released,_ = project
    cfg = frozen['configuration']['metadata']
    trace = old.complete.route_support(raw,released)
    frames = old.complete.verified_frames(parsed,x,parser,trace,cfg['boost'])
    proven = {d['dialogue_id']:d for d in raw}
    venues = joblib.load(paths.venues)
    if venues['receipt']['checkpoint']!=parser['weight_sha'] or venues['receipt']['span_model']!=sha(paths.spans):
        raise ValueError('The masked text must use the original fixed reader')
    cue = VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    spans_model = joblib.load(paths.spans)
    earlier = joblib.load(paths.prior)
    opened = joblib.load(paths.open_model)
    guard = joblib.load(paths.guard)
    excluded = {'address_not_available':0,'parser_prefix_unavailable':0}
    paired = []
    arrived = set()
    for f in frames:
        case = f.case
        saved = ids.get(case.dialogue,{}).get(case.turn)
        if saved is None:
            continue
        source_id,field = saved
        arrived.add((case.dialogue,case.turn))
        if field not in case.fields or field[1]>=case.turn:
            excluded['address_not_available'] += 1
            continue
        prefix = visible_prefix(proven[case.dialogue],case.turn)
        spans = predict_spans(spans_model,prefix)
        typed = score(cue,venues['models'],prefix)
        hints = field_text_hints(prefix,case.fields,spans)
        metadata = [old.complete.features(f,q,parser,previous,cfg['decoder'],True) for q in case.fields]
        features = np.column_stack((query_features(f,case.fields,spans,hints,True),metadata,frozen['select'].scores(metadata)))
        update = OpenUpdate(StateCorrection(f,field,parser,previous,cfg['decoder'],SUPPORT,True),earlier,spans,hints)
        row = join.record(f,update,opened,guard,field,features[case.fields.index(field)],typed,spans,'metadata')
        paired.append(((source_id,case.turn),(row,case.sources)))
    excluded['parser_prefix_unavailable'] = sum(map(len,ids.values()))-len(arrived)
    print('masked rows with unchanged read address',len(paired),excluded,flush=True)
    return paired,excluded


def with_replacements(original, original_features, masked, altered_features):
    alternate = {source:row for source,row in masked}
    if len(alternate)!=len(masked):
        raise ValueError('Duplicate augmentation for a source frame')
    final = []
    features = dict(original_features)
    replaced = []
    for before,copy in original:
        pair = alternate.pop(before.key,None)
        if pair is None:
            final.append((before,copy))
            continue
        candidate,target_sources = pair
        if (before.scenarios[0].reference!=candidate.scenarios[0].reference or copy!=target_sources
                or before.scenarios[0].field!=candidate.scenarios[0].field
                or [r.clean for r in before.scenarios if r.clean is not None]
                !=[r.clean for r in candidate.scenarios if r.clean is not None]):
            raise ValueError(f'The paired rewrite changed a gold label or read address in {before.key}')
        final.append((replace(candidate,key=before.key),copy))
        features[before.key] = altered_features[candidate.key]
        replaced.append((before.key,candidate.key,before.scenarios[0].field))
    if alternate:
        raise ValueError('An augmented prefix is missing an original labelled pair')
    return final,features,replaced


def run(paths):
    prior = json.loads(paths.train_baseline.read_bytes())
    anchor = json.loads(paths.review.read_bytes())
    if (prior['implementation']!=sha(training.__file__) or prior['inputs']['reference']!=sha(paths.reference)
            or prior['inputs']['review']!=sha(paths.review)):
        raise ValueError('The paired intervention must retain the original training baseline')
    project = projection(paths)
    aliases_with_address,excluded = binding_rows(paths,project)
    read_training,fit = witness.evidence(list(training.fitting_rows(paths)),
                                        {d['dialogue_id']:d for d in old.read_split(paths.data,'train')[0]})
    new_rows,new_features = witness.evidence([row for _,row in aliases_with_address],{d['dialogue_id']:d for d in project[3]})
    paired = [(source,updated) for (source,_),updated in zip(aliases_with_address,new_rows,strict=True)]
    training_rows,fit_tables,replaced = with_replacements(read_training,fit,paired,new_features)
    if len(training_rows)!=prior['fit_frames'] or not replaced:
        raise ValueError('Matched exposure requires one training view per original labelled frame')
    print('paired training view replacements',len(replaced),'of',len(training_rows),flush=True)
    raw_dev = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    dev,dev_features = witness.evidence(list(join.compile_rows(paths)),raw_dev)
    held,gate = training.learn(training_rows,dev,fit_tables,dev_features)
    records = training.evaluate(held,gate)
    for r in records:
        r['paired_alias'] = r.pop('train_only')
    result = diversity.summarize(records,anchor,('paired_alias',))
    atomic_json(paths.output,{'arms':result,'records':records,'original_frames':len(training_rows),
                              'matched_replacements':replaced,'ineligible':excluded,'text_sha':project[-1],
                              'inputs':{k:sha(getattr(paths,k)) for k in ('train_baseline','review','reference')},
                              'implementation':sha(__file__)})
    print('matched paired alias scores',result['paired_alias']['best'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('prepare','run'))
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','review','train_baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.mode=='prepare':
        prepared = projection(args)
        atomic_json(args.output,{'text_sha':prepared[-1],'dialogues':len(prepared[3]),
                                 'eligible':sum(map(len,prepared[4].values()))})
    else:
        run(args)
