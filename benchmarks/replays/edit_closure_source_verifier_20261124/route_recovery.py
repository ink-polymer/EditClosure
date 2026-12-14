"""Calibrate explicit route candidates on alias-masked dev, then replay the old cohort."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import joblib
from scipy import sparse

from benchmarks.benchmark_edit_closure_replan import summarize
from benchmarks.benchmark_edit_closure_source_verifier import make_frames
from benchmarks.edit_closure_copy_challenge import encode
from benchmarks.edit_closure_crosswoz import ARCHIVES, public_frames, to_dialogue
from benchmarks.edit_closure_entities import TAXI, build_dialogues, canonical, public_features
from benchmarks.edit_closure_multiwoz_reader import text_matrix
from benchmarks.edit_closure_route_recovery import RouteOverlay, visible_routes
from benchmarks.edit_closure_source_cohort import frame_record, past_taxi_prefixes, read_archive, released
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


ROOT = artifact_path(__file__).parent
SCALES = (0., .5, 2., 8.)


def masked_development(root):
    raw, acts, cues, cohort = [], {}, {}, {}
    released_val = read_archive(root/'val.json.zip', 'val.json', ARCHIVES['val'])
    for identity, obj in sorted(released_val.items()):
        d, actions = to_dialogue(identity, obj)
        if not any(public_frames(d, actions)):
            continue
        for turn in d['turns']:
            turn['utterance'] = TAXI.sub('car', turn['utterance'])
        seen, candidates = past_taxi_prefixes(d, actions, obj['messages'])
        if not candidates:
            continue
        key = f'alias-dev:{identity}'
        d['dialogue_id'] = key
        raw.append(d)
        acts[key], cues[key], cohort[key] = actions, seen, candidates
    return raw, acts, cues, cohort, released_val


def sweep_data(root, past, stage):
    if stage == 'develop':
        return masked_development(root)
    raw, acts, cues, cohort, _ = released(root, past)
    original = read_archive(root/'train.json.zip', 'train.json', ARCHIVES['train'])
    return raw, acts, cues, cohort, original


def run(stage, root, past, weights, cache, reader, parser_path, old_path, output):
    parser, old, model = joblib.load(parser_path), joblib.load(old_path), joblib.load(ROOT/'frozen.joblib')
    raw, acts, cues, cohort, original = sweep_data(root, past, stage)
    dense, texts, text_digest = encode(raw, weights, cache/stage, parser['weight_sha'])
    routes = parser['routes']
    dialogues = [replace(d, prefixes=tuple(replace(t, taxi_seen=t.timestamp in cues[d.key]) for t in d.prefixes))
                 for d in build_dialogues(raw, acts, routes['vocab'], routes['places'])]
    features, _ = text_matrix(texts, dense, joblib.load(reader)['vectorizer'])
    matrix = sparse.hstack((features, public_features(dialogues)), format='csr')
    pair = {(d['dialogue_id'], when): value for d in raw
            for when, value in visible_routes(d, original[d['dialogue_id'].split(':', 1)[1]]['messages']).items()}
    public = {(d['dialogue_id'], int(t['turn_id'])): canonical(t['utterance']) for d in raw for t in d['turns']}
    wanted = {(key, i) for key, frames in cohort.items() for i in frames}
    if stage == 'develop':
        grid = SCALES
    else:
        settings = json.loads((ROOT/'route-development.json').read_bytes())
        grid = (0., settings['chosen']) if settings['chosen'] > 0 else (0.,)
        original_result = json.loads((ROOT/'confirmation.json').read_bytes())
        if original_result['text_sha'] != text_digest:
            raise ValueError('Retrospective replay must preserve the original unseen inputs')
    results, records = [], {}
    for boost in grid:
        overlay = RouteOverlay(pair, public, boost) if boost else None
        frames = make_frames(dialogues, matrix, parser, overlay)
        if {(f.case.dialogue, f.case.turn) for f in frames} != wanted:
            raise ValueError('Route candidates changed the tested cohort')
        rows = [frame_record(f, parser, old, model) for f in frames]
        score = summarize(rows)
        print(stage, 'public route scale', boost, score['accuracy'], 'source', score['source_accuracy'], flush=True)
        results.append({'boost': boost, **score})
        if stage == 'replay':
            records[str(boost)] = rows
    baseline = results[0]
    allowed = [s for s in results[1:] if s['accuracy']['ec2'] > baseline['accuracy']['ec2'] and
               s['source_accuracy']['ec2'] >= baseline['source_accuracy']['ec2']]
    choice = max(allowed, key=lambda s: s['accuracy']['ec2'], default=baseline)
    atomic_json(output, {'kind': 'alias-masked development' if stage == 'develop' else 'retrospective only',
                         'chosen': choice['boost'], 'results': results, 'records': records, 'text_sha': text_digest,
                         'has_public_route_pair': sum(k in pair for k in wanted), 'model_sha': sha(ROOT/'frozen.joblib')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop', 'replay'))
    fields = ('root', 'past', 'weights', 'cache', 'reader', 'parser', 'old', 'output')
    for name in fields:
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.stage, *(getattr(args, field) for field in fields))
