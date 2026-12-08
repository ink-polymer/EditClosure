"""Source intake and causal data views for the native Microsoft Frames task."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.io import atomic_json, sha
from . import edit_closure_holdout_intake as intake
from . import edit_closure_mpnet_snapshot as mpnet
from .edit_closure_copy_challenge import ARCHIVE_SHA as DSTC9_SHA, encode
from .edit_closure_crosswoz import ARCHIVES
from .prepare_edit_closure_bitod_splits import SPLIT_DIGESTS
from .results.edit_closure_blind_intake_20261126.audit_timed_dialogue_releases import FRAMES_SHA
from .results.edit_closure_blind_intake_20261126.prepare_dialmage import RELEASE as DIALMAGE_SHA
from .results.edit_closure_blind_intake_20261126.verify_dialmage_annotations import overlap_receipts
from .results.edit_closure_factorial_20261126.audit_bitod import read as read_bitod


RESULTS = Path(__file__).resolve().parent/'results'
PRIOR = RESULTS/'edit_closure_blind_intake_20261126/timed-dialogue-source-audit-20261201.json'
BITOD = RESULTS/'edit_closure_icml_confirm_20261206/linux-response-equivalent/bitod-paper-run'
NATIVE_COPY = RESULTS/'edit_closure_copy_confirmation_20261206/exploratory-ai-draft'
SALT = 'editclosure-ms-frames-one-field-20261206'
FAMILY = 348 + 16 + 16
MULTIWOZ21_SHA = 'd377a176f5ec82dc9f6a97e4653d4eddc6cad917704c1aaaa5a8ee3e79f63a8e'


def original(path):
    if sha(path) != FRAMES_SHA:
        raise ValueError('Expected the pinned official Microsoft Frames archive')
    with ZipFile(path) as z:
        payload = z.read('Frames-dataset/frames.json')
    if sha256(payload).hexdigest() != intake.read(PRIOR)['frames']['json_sha256']:
        raise ValueError('The official JSON changed since the corpus audit')
    rows = json.loads(payload)
    by_id = {d['id']: d for d in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate Frames source dialogue ID')
    return by_id


def menu(snapshots):
    return tuple(sorted((frame['frame_id'], slot) for frame in snapshots for slot in frame['info']))


def frame_keys(dialogues):
    for d, conversation in dialogues.items():
        previous = ()
        for t, row in enumerate(conversation['turns']):
            if row['author'] == 'user' and len(menu(previous)) >= 2:
                yield d, t
            previous = row['labels']['frames']


def old_archive(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Unexpected old dialogue archive {path.name}')
    with ZipFile(path) as z:
        parsed = json.loads(z.read(path.name.removesuffix('.zip')))
    return {d: tuple(t['content'] for t in row['messages']) for d, row in parsed.items()}


def fresh_source_check(dialogues, args):
    receipt = intake.read(PRIOR)
    if (receipt['prior_index_digests'] != intake.PRIOR_DIGESTS
            or receipt['frames']['archive_sha256'] != FRAMES_SHA
            or receipt['reviewed_bitod_index_sha256'] != intake.public_lineage.BITOD_INDEX_SHA
            or any(x['cross_corpus_id_string_matches'] or x['normalized_transcript_matches']
                   for x in receipt['frames']['overlap'].values())):
        raise ValueError('Original full-corpus independence receipt changed')
    if sha(args.dialmage) != DIALMAGE_SHA or sha(args.bitod) != SPLIT_DIGESTS['test']:
        raise ValueError('Expected the pinned recent dialogue archives')

    old = {f'crosswoz_{split}': old_archive(args.crosswoz/f'{split}.json.zip', digest)
           for split, digest in ARCHIVES.items()}
    old['dstc9'] = old_archive(args.crosswoz/'dstc9-250.json.zip', DSTC9_SHA)
    if sha(args.multiwoz21) != MULTIWOZ21_SHA:
        raise ValueError('Expected the pinned Cambridge MultiWOZ 2.1 release')
    with ZipFile(args.multiwoz21) as z:
        multi = json.loads(z.read('MULTIWOZ2.1/data.json'))
    old['multiwoz21'] = {k: tuple(t['text'] for t in d['log']) for k, d in multi.items()}
    old['dialmage'] = {k: tuple(t['text'] for t in d['log'])
                      for k, d in intake.read(args.dialmage).items()}
    old['bitod_test'] = {k: tuple(e['Text'] for e in d['Events']
                               if e['Agent'] in ('User', 'Wizard') and e.get('Text'))
                         for k, d in read_bitod(args.bitod).items()}
    bitod_scores = intake.read(BITOD/'test-predictions.json')['frames']
    dialect_lock = intake.read(NATIVE_COPY/'lock.json')
    if ({r['key'][0] for r in bitod_scores} - old['bitod_test'].keys()
            or {r['native_id'] for r in dialect_lock['roster']} - old['dialmage'].keys()):
        raise ValueError('Recent archives do not cover all previously scored dialogues')

    prior_raw = tuple(turns for domain in old.values() for turns in domain.values())
    prior_prefixes = set().union(*(set(intake.prefix_fingerprints(t)) for t in prior_raw))
    reviewed = intake.public_lineage.read_reviewed_bitod()
    prior_full = set().union(
        (tuple(intake.prefix_fingerprints(t))[-1] for t in prior_raw),
        (p[0] for p in reviewed.values()),
        intake.public_lineage.read_index(include_override_single_turns=False),
    )
    source_turns = {d: tuple(row['text'] for row in conv['turns']) for d, conv in dialogues.items()}
    prefixes = {d: tuple(intake.prefix_fingerprints(t)) for d, t in source_turns.items()}
    cases = {(d, t): (prefixes[d][-1], {}, prefixes[d][t]) for d, t in frame_keys(dialogues)}
    id_hits = set(dialogues) & set().union(*(set(domain) for domain in old.values()))

    def word_hits(index, rows):
        targets = intake.word_stream_targets((r['text_sha256'], intake.transcript_words(r['turn_text'])) for r in rows)
        old_words = (intake.transcript_words(turns) for turns in prior_raw)
        found, embedded = set(), set()
        for words in old_words:
            found.update(intake.word_prefix_hits(words, index))
            embedded.update(intake.contained_word_hits(words, targets))
        return found, embedded

    excluded, overlap = overlap_receipts(
        cases, source_turns, prior_full,
        lambda wanted: wanted & prior_prefixes | intake.reviewed_prefix_matches(reviewed, wanted, source_turns.values()),
        match_prior_words=word_hits,
        match_reviewed_words=lambda index, rows: intake.reviewed_word_overlaps(
            index, rows, intake.public_lineage.read_reviewed_bitod_words()),
        exact_derived_texts=intake.public_lineage.read_override_single_turns(),
    )
    blocked = {d for d, _ in excluded} | id_hits
    accepted = {d for d, _ in cases} - blocked
    train = {d for d in accepted if int(sha256(f'{SALT}/{d}'.encode()).hexdigest(), 16) % 4 != 0}
    splits = {'train': train, 'test': accepted-train}
    roster = {name: [[d, t] for d, t in cases if d in ids] for name, ids in splits.items()}
    return {'stage': 'frames_source_locked', 'source': sha(args.archive), 'implementation': sha(__file__),
            'prior_audit': sha(PRIOR), 'prior_full_dialogue_coverage': receipt['frames']['overlap'],
            'supplemental_raw_counts': {k: len(v) for k, v in old.items()},
            'prior_scored_recent': {'dialmage': 330, 'bitod_test': len(bitod_scores)},
            'recent_sources': {'dialmage': sha(args.dialmage), 'bitod_test': sha(args.bitod)},
            'prior_word_index_sha256': intake.public_lineage.BITOD_WORDS_SHA,
            'transcript_screen': overlap, 'excluded_dialogues': sorted(blocked), 'id_hits': sorted(id_hits),
            'roster': roster, 'split_salt': SALT, 'split_dialogues': {k: sorted(v) for k, v in splits.items()},
            'weights': mpnet.FILES, 'budget': 1, 'noise_rate': .25, 'family': FAMILY,
            'bootstrap_draws': 500_000, 'strict_positive_lower_bound': True}


def encode_public(dialogues, locked, weights, cache):
    include = set(locked['split_dialogues']['train']) | set(locked['split_dialogues']['test'])
    data = [{'dialogue_id': d, 'turns': [
        {'turn_id': str(i), 'utterance': row['text'], 'speaker': 'USER' if row['author'] == 'user' else 'SYSTEM'}
        for i, row in enumerate(item['turns'])]} for d, item in dialogues.items() if d in include]
    with mpnet.verified_snapshot(weights) as verified:
        features, _, digest = encode(data, verified, cache, mpnet.FILES['model.safetensors'])
    from .edit_closure_multiwoz_reader import raw_text
    keys = [(d, t) for d, t, _, _ in raw_text(data)]
    return {k: v for k, v in zip(keys, features, strict=True)}, digest


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('archive', 'crosswoz', 'multiwoz21', 'dialmage', 'bitod', 'output', 'weights', 'cache'):
        cli.add_argument('--'+name, required=True, type=Path)
    args = cli.parse_args()
    dialogues = original(args.archive)
    lock = fresh_source_check(dialogues, args)
    atomic_json(args.output/'roster-lock.json', lock)
    print('Locked dialogue split', {k: len(v) for k, v in lock['split_dialogues'].items()},
          'eligible turns', {k: len(v) for k, v in lock['roster'].items()}, flush=True)
    features, digest = encode_public(dialogues, lock, args.weights, args.cache)
    atomic_json(args.output/'encoder-receipt.json', {'text_sha256': digest, 'public_prefixes': len(features),
                                                     'features_sha256': sha(args.cache/'dstc9-250.npz')})


if __name__ == '__main__':
    main()
