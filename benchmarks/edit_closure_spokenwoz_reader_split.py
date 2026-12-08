"""Freeze supervised and fresh SpokenWOZ dialogue partitions for reader development."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import joblib

from experiments.io import atomic_json, sha
from .edit_closure_crosswoz import public_frames
from .edit_closure_spokenwoz_dev import DEV_IDS, DEV_RELEASE, check_input, parse_inputs
from .edit_closure_spokenwoz import RELEASE_SHA, dialogue, encode, fingerprint, references


FIT_FRAMES = 1834
FRESH_DIALOGUES = 110
SALT = 'editclosure-spoken-reader-20261125-v1'


def split(paths):
    for attr, digest in (('dev_release', DEV_RELEASE), ('dev_ids', DEV_IDS), ('test_release', RELEASE_SHA)):
        check_input(getattr(paths, attr), digest)
    old = references(paths.data, paths.past, paths.sgd)
    blocked = set.union(*(r[2] for r in old.values()))
    old_ids = set.union(*(r[1] for r in old.values()))
    archive = json.loads(paths.dev_release.read_bytes())
    dev_ids = set(paths.dev_ids.read_text().splitlines())
    evaluated = json.loads(paths.test_release.read_bytes())
    test_ids = {k.casefold().removesuffix('.json') for k in (*dev_ids, *evaluated)}
    blocked.update(fingerprint(t['text'] for t in d['log']) for d in (*evaluated.values(), *(archive[k] for k in dev_ids)))
    del evaluated
    possible = []
    seen = set()
    held_ids = sorted(set(archive)-dev_ids, key=lambda k: sha256(f'{SALT}:{k}'.encode()).digest())
    for identity in held_ids:
        if identity.casefold().removesuffix('.json') in test_ids:
            continue
        record = archive[identity]
        text = fingerprint(t['text'] for t in record['log'])
        if text in blocked or text in seen:
            continue
        seen.add(text)
        raw, acts = dialogue(identity, record['log'])
        frames = tuple(public_frames(raw, acts))
        if frames:
            possible.append((raw, acts, text, frames))
    independent = [entry for entry in possible if entry[0]['dialogue_id'].split(':', 1)[1].casefold().removesuffix('.json') not in old_ids]
    if len(independent) < FRESH_DIALOGUES:
        raise ValueError(f'Only {len(independent)} independent public dialogues')
    result = {'fresh': independent[:FRESH_DIALOGUES], 'fit': []}
    held = {d['dialogue_id'] for d, *_ in result['fresh']}
    count = 0
    for raw, acts, digest, turns in possible:
        if raw['dialogue_id'] in held:
            continue
        chosen = turns[:FIT_FRAMES-count]
        result['fit'].append((raw, acts, digest, chosen))
        count += len(chosen)
        if count == FIT_FRAMES:
            break
    if count != FIT_FRAMES:
        raise ValueError(f'Only {count} of the {FIT_FRAMES} equivalent-budget fit frames are available')
    return result


def run(paths):
    result = split(paths)
    parser = joblib.load(paths.parser)
    paths.output.mkdir(parents=True)
    atomic_json(paths.output/'roster.json', {'source': sha(__file__), 'seed': SALT,
                'release': DEV_RELEASE, 'fresh_prior_ids_excluded': True, 'prior_transcripts_excluded': True,
                'cohorts': {g: [{'dialogue': d['dialogue_id'], 'transcript': t, 'turns': ids}
                                for d, _, t, ids in rows] for g, rows in result.items()}})
    for group, rows in result.items():
        print(group, len(rows), 'dialogues', sum(len(ids) for _, _, _, ids in rows), 'frames', flush=True)
        raw = [d for d, *_ in rows]
        _, _, digest = encode(raw, paths.weights, paths.cache/group, parser['weight_sha'])
        atomic_json(paths.output/f'{group}.json', {'role': group, 'roster': sha(paths.output/'roster.json'),
                    'raw': raw, 'acts': {d['dialogue_id']: actions for d, actions, *_ in rows},
                    'text_sha': digest, 'embedding_sha': sha(paths.cache/group/'dstc9-250.npz')})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    parse_inputs(cli)
    cli.add_argument('--parser', type=Path, required=True)
    run(cli.parse_args())
