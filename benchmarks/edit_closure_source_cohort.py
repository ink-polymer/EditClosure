"""Confirm on unused English dialogues identified by earlier public taxi acts."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
from scipy import sparse

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_copy_rank import RATE, other_queries, pick_query, replay_query
from .benchmark_edit_closure_replan import source_signature, summarize
from .benchmark_edit_closure_source_verifier import acquisition_features, make_frames, replays
from .edit_closure_copy_challenge import ARCHIVE_SHA, encode
from .edit_closure_copy_rank import query_features
from .edit_closure_crosswoz import ARCHIVES, public_frames, read_split, to_dialogue
from .edit_closure_entities import HISTORY, VENUES, build_dialogues, log_fields, public_features
from .edit_closure_entity_belief import valid
from .edit_closure_multiwoz_reader import text_matrix, transcript_hash
from .edit_closure_noisy_dialogue import SEEDS


def read_archive(path, member, expected):
    if sha(path) != expected:
        raise ValueError(f'Unexpected archive for {member}')
    with ZipFile(path) as archive:
        return json.loads(archive.read(member))


def past_taxi_prefixes(dialogue, actions, messages):
    """A taxi act is visible only to later turns, with its values hidden."""
    visible, candidates = set(), {}
    seen = False
    counts = [0]*len(VENUES)
    for turn, message in zip(dialogue['turns'], messages, strict=True):
        timestamp = int(turn['turn_id'])
        if seen and turn['speaker'] == 'USER':
            visible.add(timestamp)
            if sum(counts) >= 2:
                candidates[timestamp] = tuple(counts)
        seen |= any(str(act[1]).casefold() == 'taxi' for act in message['dialog_act'])
        for domain, _ in log_fields(turn, actions[turn['turn_id']]):
            counts[domain] = min(HISTORY, counts[domain]+1)
    return visible, candidates


def released(root, old):
    fitted, _, _ = read_split(root, 'train')
    prior = [d for split in ('val', 'test') for d in read_split(root, split)[2]]
    external = read_archive(root/'dstc9-250.json.zip', 'dstc9-250.json', ARCHIVE_SHA)
    prior.extend({'turns': [{'utterance': m['content']} for m in record['messages']]} for record in external.values())
    multiwoz = {transcript_hash(d) for path in old.glob('*/dialogues_*.json') for d in json.loads(path.read_bytes())}
    if not multiwoz:
        raise ValueError('The earlier MultiWOZ corpora are required for the provenance audit')
    used_ids = {d['dialogue_id'] for d in fitted}
    used_text = multiwoz | {transcript_hash(d) for d in [*fitted, *prior]}
    raw, acts, cues, eligible = [], {}, {}, {}
    duplicates = 0
    for identity, obj in sorted(read_archive(root/'train.json.zip', 'train.json', ARCHIVES['train']).items()):
        d, a = to_dialogue(identity, obj)
        original = d['dialogue_id']
        if original in used_ids:
            continue
        if any(public_frames(d, a)):
            raise ValueError('Cohort includes a dialogue used by the prior training parser')
        visible, qualifies = past_taxi_prefixes(d, a, obj['messages'])
        if not qualifies:
            continue
        digest = transcript_hash(d)
        if digest in used_text:
            duplicates += 1
            continue
        used_text.add(digest)
        key = f'crosswoz-en-unused:{identity}'
        d['dialogue_id'] = key
        raw.append(d)
        acts[key], cues[key], eligible[key] = a, visible, qualifies
    return raw, acts, cues, eligible, {'previous_fitting_dialogues': len(fitted), 'duplicates_removed': duplicates,
                                      'diagnostic_dstc9_dialogues_excluded': len(external),
                                      'distinct_prior_multiwoz_texts': len(multiwoz), 'source_sha': ARCHIVES['train']}


def frame_record(frame, parser, old, learned, selected=None):
    case = frame.case
    fields = case.fields
    gate = learned['gate']
    if selected is None:
        other = other_queries(frame.rank)
        if gate is None:
            options = (old['ranker'], old['blend'], parser['trust']) if old['forecast'] else ()
            features = [query_features(frame.rank, q, *options) for q in fields]
            utility = old
        else:
            features = [acquisition_features(frame, q, parser, old, learned['model'], gate) for q in fields]
            utility = learned
        main = fields[pick_query(features, utility['utility'], fields.index(other['ec2']), utility['margin'])]
        independently = fields[pick_query(features, utility['local'], fields.index(other['local_analytic']), utility['local_margin'])]
        selected = {'replan': main, 'ec2': other['ec2'], 'independent': independently, 'mi': other['mi'], 'same_read_fixed': main}
    initial = case.worlds[frame.rank.start]
    start = source_signature(initial)
    correct = sum(s >= 0 and p == s for p, s in zip(start, case.sources, strict=True))
    labels = sum(s >= 0 for s in case.sources)
    baseline = int(valid(initial.answer, case.reference))
    row = {'dialogue': case.dialogue, 'turn': case.turn, 'candidates': fields, 'selected': selected,
           'source_labels': labels, 'wrong_sources_before': labels-correct,
           'support': any(valid(w.answer, case.reference) for w in case.worlds),
           'expected': {'no_read': baseline}, 'source': {'no_read': correct}, 'repaired_source': {'no_read': 0.},
           'source_and_state': {'no_read': 0.}, 'changed': {'no_read': 0.}, 'sampled': {'no_read': [baseline]*len(SEEDS)},
           'clean': {}, 'start': {'plan': initial.plan, 'answer': initial.answer, 'sources': start},
           'reference': [sorted(v) for v in case.reference], 'reference_sources': case.sources}
    solved = {}
    for method, field in selected.items():
        key = (field, method == 'independent', method == 'same_read_fixed')
        if key not in solved:
            q, local, fixed = key
            if gate is None:
                solved[key] = replay_query(frame.rank, q, parser['trust'], old['ranker'], old['blend'],
                                           local=local, fixed=fixed, source_penalty=learned['source_penalty'])
            else:
                solved[key] = replays(frame, q, parser, old, learned['model'], [gate], local=local, fixed=fixed,
                                      protect_route=learned.get('protect_route', False))[0]
        r = solved[key]
        for name, value in zip(('expected', 'source', 'repaired_source', 'source_and_state', 'changed', 'sampled', 'clean'),
                               (r.exact, r.sources, r.source_repairs, r.joint_repairs, r.changed, r.sampled, r.clean), strict=True):
            row[name][method] = value
    return row


def run(root, past, weights, cache, reader, parser_path, old_path, bundle, development, output):
    model, parser, old = joblib.load(bundle), joblib.load(parser_path), joblib.load(old_path)
    manifest = json.loads(development.read_bytes())
    if manifest['bundle_sha'] != sha(bundle) or model['reader_sha'] != sha(reader) or model['parser_sha'] != sha(parser_path) or model['prior_policy_sha'] != sha(old_path):
        raise ValueError('Holdout requires the frozen development bundle and parser')
    raw, acts, cues, cohort, trace = released(root, past)
    dense, texts, text_sha = encode(raw, weights, cache, parser['weight_sha'])
    routes = parser['routes']
    dialogues = build_dialogues(raw, acts, routes['vocab'], routes['places'])
    dialogues = [replace(d, prefixes=tuple(replace(p, taxi_seen=p.timestamp in cues[d.key]) for p in d.prefixes))
                 for d in dialogues]
    original_text, _ = text_matrix(texts, dense, joblib.load(reader)['vectorizer'])
    matrix = sparse.hstack((original_text, public_features(dialogues)), format='csr')
    frames = make_frames(dialogues, matrix, parser)
    proposed = {(f.case.dialogue, f.case.turn) for f in frames}
    wanted = {(key, t) for key, timestamps in cohort.items() for t in timestamps}
    if proposed != wanted:
        raise ValueError('Evaluation changed the independently defined cohort')
    rows = [frame_record(f, parser, old, model) for f in frames]
    result = summarize(rows)
    atomic_json(output, {'bundle_sha': sha(bundle), 'text_sha': text_sha, 'gate': model['gate'], 'trace': trace,
                         'weight_sha': parser['weight_sha'], 'primary': result, 'rows': rows})
    print('unused held-out', result['dialogues'], result['frames'], result['accuracy'], result['contrasts'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    fields = ('root', 'past', 'weights', 'cache', 'reader', 'parser', 'old', 'bundle', 'development', 'output')
    for field in fields:
        cli.add_argument('--'+field, type=Path, required=True)
    args = cli.parse_args()
    run(*(getattr(args, item) for item in fields))
