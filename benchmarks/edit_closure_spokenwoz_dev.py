"""Lock the official SpokenWOZ development roster before one-read diagnosis."""

from argparse import ArgumentParser
import json
from pathlib import Path

import joblib

from experiments.io import atomic_json, sha
from .edit_closure_spokenwoz import RELEASE_SHA, dialogue, encode, fingerprint, references
from .edit_closure_crosswoz import public_frames


DEV_RELEASE = '017db5b19f6b6e7c1173aadce2ea6ab204c19f6c8f4359d91d0b9fb3d007b58d'
DEV_IDS = 'f79f5a80afe428a667cfa4a0aed41fe235507c41071fd44647ae85b862089515'


def check_input(path, digest):
    if sha(path) != digest:
        raise ValueError(f'Unexpected release: {path}')


def release(paths):
    for name, digest in (('dev_release', DEV_RELEASE), ('dev_ids', DEV_IDS), ('test_release', RELEASE_SHA)):
        check_input(getattr(paths, name), digest)
    ids = paths.dev_ids.read_text().splitlines()
    if len(ids) != 500 or len(set(ids)) != len(ids):
        raise ValueError('Expected the exact 500-dialogue official dev list')
    old = references(paths.data, paths.past, paths.sgd)
    old_text = set.union(*(source[2] for source in old.values()))
    test = json.loads(paths.test_release.read_bytes())
    test_text = {fingerprint(t['text'] for t in value['log']) for value in test.values()}
    test_ids = {k.casefold().removesuffix('.json') for k in test}
    del test
    raw, acts, roster, exclusions = [], {}, [], {}
    seen = set()
    archive = json.loads(paths.dev_release.read_bytes())
    dev_keys = set(ids)
    previous_in_pack = {fingerprint(t['text'] for t in d['log']) for k, d in archive.items() if k not in dev_keys}
    for identity in sorted(ids):
        value = archive[identity]
        key_id = identity.casefold().removesuffix('.json')
        transcript = fingerprint(t['text'] for t in value['log'])
        if key_id in test_ids or transcript in test_text:
            exclusions[identity] = 'spokenwoz_test_overlap'
        elif transcript in old_text or transcript in seen or transcript in previous_in_pack:
            exclusions[identity] = 'other_release_text_overlap'
        else:
            converted, actions = dialogue(identity, value['log'])
            eligible = list(public_frames(converted, actions))
            if eligible:
                key = converted['dialogue_id']
                raw.append(converted)
                acts[key] = actions
                roster.append({'dialogue': key, 'transcript_sha': transcript, 'turns': eligible,
                               'multiwoz_id_match': key_id in old['multiwoz22'][1]})
        seen.add(transcript)
    if not raw or not any(not r['multiwoz_id_match'] for r in roster):
        raise ValueError('No independent eligible dev dialogues')
    return raw, acts, {'dev_release_sha': DEV_RELEASE, 'dev_ids_sha': DEV_IDS, 'test_release_sha': RELEASE_SHA,
                       'dev_total': len(ids), 'train_in_release': len(archive) - len(ids),
                       'checked_previous': {k: v[0] for k, v in old.items()}, 'exclusions': exclusions,
                       'dialogues': roster}


def parse_inputs(cli):
    for name in ('dev_release', 'dev_ids', 'test_release', 'data', 'past', 'sgd', 'weights', 'cache', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    parse_inputs(cli)
    cli.add_argument('--parser', type=Path, required=True)
    paths = cli.parse_args()
    if paths.output.exists():
        cli.error('Use a new roster output')
    raw, _, roster = release(paths)
    main = [r for r in roster['dialogues'] if not r['multiwoz_id_match']]
    print(f"Official dev: {len(roster['dialogues'])} eligible dialogues, {sum(len(r['turns']) for r in roster['dialogues'])} frames; "
          f"no prior MultiWOZ ID: {len(main)} dialogues, {sum(len(r['turns']) for r in main)} frames", flush=True)
    parser = joblib.load(paths.parser)
    features, _, digest = encode(raw, paths.weights, paths.cache/'spokenwoz-dev', parser['weight_sha'])
    atomic_json(paths.output, {**roster, 'source_sha': sha(__file__), 'input_text_sha': digest,
                'embedding_sha': sha(paths.cache/'spokenwoz-dev'/'dstc9-250.npz'), 'embedding_shape': features.shape,
                'mpnet_sha': parser['weight_sha']})
