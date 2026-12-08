"""Adapt the public SpokenWOZ test release to the frozen five-slot interface."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import joblib

from experiments.io import atomic_json, sha
from .edit_closure_copy_challenge import encode
from .edit_closure_crosswoz import public_frames
from .edit_closure_entities import NULLS, SLOTS, canonical
from .results.edit_closure_paper_matrix_20261125.audit_public_alternatives import fingerprint, references


RELEASE_SHA = '96b6ff493a8294ffaf03021c024ef4aa2bfe92f980b84c029c81f2aa0f07f728'


def dialogue(identity, steps):
    raw, acts = [], {}
    if len(steps) % 2:
        raise ValueError(f'Missing system-side state snapshot in {identity}')
    for when, step in enumerate(steps):
        speaker = ('USER', 'SYSTEM')[when % 2]
        if step['tag'].upper() != speaker:
            raise ValueError(f'Unexpected turn order at {identity}/{when}')
        frames = []
        if speaker == 'USER':
            state = steps[when + 1]['metadata']
            values = {}
            for slot in SLOTS:
                domain, name = slot.split('-', 1)
                value = canonical(state[domain]['semi'][name])
                if value not in NULLS:
                    values[slot] = [value]
            frames.append({'state': {'slot_values': values}, 'slots': []})
        turn = str(when)
        raw.append({'turn_id': turn, 'speaker': speaker, 'utterance': step['text'], 'frames': frames})
        acts[turn] = {'dialog_act': step['dialog_act']}
    return {'dialogue_id': 'spokenwoz:' + identity, 'turns': raw}, acts


def release(path, crosswoz, multiwoz, sgd):
    if sha(path) != RELEASE_SHA:
        raise ValueError('Expected the pinned public SpokenWOZ text release')
    old = references(crosswoz, multiwoz, sgd)
    old_text = set.union(*(v[2] for v in old.values()))
    multiwoz_ids = old['multiwoz22'][1]
    raw, acts, roster = [], {}, []
    seen = set()
    source = json.loads(path.read_bytes())
    for identity, value in sorted(source.items()):
        transcript = fingerprint(t['text'] for t in value['log'])
        if transcript in old_text or transcript in seen:
            raise ValueError(f'Overlapping normalized transcript at {identity}')
        seen.add(transcript)
        converted, log = dialogue(identity, value['log'])
        eligible = list(public_frames(converted, log))
        if not eligible:
            continue
        key = converted['dialogue_id']
        raw.append(converted)
        acts[key] = log
        roster.append({'dialogue': key, 'transcript_sha': transcript, 'turns': eligible,
                       'multiwoz_id_match': identity.casefold().removesuffix('.json') in multiwoz_ids})
    conservative = [r for r in roster if not r['multiwoz_id_match']]
    counts = [len(roster), sum(len(r['turns']) for r in roster), len(conservative),
              sum(len(r['turns']) for r in conservative)]
    if counts != [102, 851, 35, 287] or len(source) != 1000:
        raise ValueError(f'Public eligibility roster changed: {counts}')
    reference_digest = sha256(json.dumps([(k, n, sorted(ids), sorted(text))
        for k, (n, ids, text) in old.items()]).encode()).hexdigest()
    return raw, acts, {'archive_sha': RELEASE_SHA, 'reference_sha': reference_digest,
                       'released': len(source), 'old_dialogues': {k: v[0] for k, v in old.items()},
                       'dialogues': roster}


def parse_inputs(cli):
    for name in ('release', 'data', 'past', 'sgd', 'weights', 'cache', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    parse_inputs(cli)
    cli.add_argument('--parser', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new roster output')
    source, _, roster = release(args.release, args.data, args.past, args.sgd)
    parser = joblib.load(args.parser)
    features, _, digest = encode(source, args.weights, args.cache, parser['weight_sha'])
    atomic_json(args.output, {**roster, 'adapter_sha': sha(__file__), 'input_text_sha': digest,
                              'embedding_sha': sha(args.cache/'dstc9-250.npz'),
                              'embedding_shape': features.shape, 'mpnet_sha': parser['weight_sha']})
