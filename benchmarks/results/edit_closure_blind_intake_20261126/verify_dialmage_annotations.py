"""Check independent DialMAGE annotation receipts without scheduling a benchmark."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmarks import edit_closure_holdout_intake as intake
from benchmarks.edit_closure_entities import NULLS, SLOTS, canonical
from benchmarks.results.edit_closure_blind_intake_20261126 import prepare_dialmage
from experiments.io import atomic_json, sha


def indexed(queue):
    frames = {}
    for example in queue['cases']:
        for frame in example['frames']:
            key = example['source_id'], frame['turn']
            if key in frames or frame['prefix'][-1]['speaker'] != 'USER':
                raise ValueError(f'Unexpected annotation frame {key}')
            address = {tuple(x['field']): canonical(x['logged_value']) for x in frame['addresses']}
            if (len(address) != len(frame['addresses'])
                    or any(d not in range(len(SLOTS)-2) or t >= frame['turn'] or v in NULLS
                           for (d, t), v in address.items())):
                raise ValueError(f'Duplicate, invalid or future address in annotation queue at {key}')
            prefix = tuple(intake.prefix_fingerprints(row['utterance'] for row in frame['prefix']))[-1]
            frames[key] = (example['transcript_sha256'], address, prefix)
    return frames


def overlap_receipts(frames, source_turns, old_text, match_prior, *, match_prior_words=None, match_old_scored_words=None,
                     match_reviewed_words=None, exact_derived_texts=frozenset()):
    source_prefixes = {source: tuple(intake.prefix_fingerprints(turns)) for source, turns in source_turns.items()}
    targets = defaultdict(set)
    scored_by_source = defaultdict(set)
    for (source, _), (transcript, _, prefix) in frames.items():
        scored_by_source[source].add(prefix)
        targets[prefix].add(source)
        targets[transcript].add(source)
    scored = set().union(*scored_by_source.values())
    # A scored prefix can also occur at an unscored turn in another source.
    hits = match_prior(scored)
    repeated = {p for p, n in Counter(p for prefixes in source_prefixes.values() for p in scored.intersection(prefixes)).items()
                if n > 1}
    old_sources = {key[0] for key, (_, _, p) in frames.items() if p in hits}
    exact = {source for source, prefixes in source_prefixes.items() if prefixes[-1] in exact_derived_texts}
    extended = {source for source, prefixes in source_prefixes.items() if not old_text.isdisjoint(prefixes)}
    shared = {source for source, prefixes in source_prefixes.items() if not repeated.isdisjoint(prefixes)}
    embedded, shifted = set(), set()
    known = old_text | targets.keys()
    for source, turns in source_turns.items():
        matches = intake.embedded_transcripts(turns, known)
        if not matches.isdisjoint(old_text):
            embedded.add(source)
        related = {other for digest in matches for other in targets.get(digest, ()) if other != source}
        if related:
            shifted.add(source)
            shifted.update(related)
    rows = []
    sources_by_text = defaultdict(set)
    for source, prefixes in source_prefixes.items():
        text = prefixes[-1]
        sources_by_text[text].add(source)
        rows.append({'text_sha256': text, 'turn_text': source_turns[source],
                     'prefixes': (prefixes, scored_by_source[source])})
    word_index = intake.scored_word_prefixes(rows)
    prior_scored_words, prior_embedded_words = (match_prior_words(word_index, rows)
                                                if match_prior_words is not None and word_index else (set(), set()))
    shared_words = set()
    for row in rows:
        text = row['text_sha256']
        matches = intake.word_prefix_hits(intake.transcript_words(row['turn_text']), word_index) - {text}
        if matches:
            shared_words.update(matches | {text})
    old_scored_words = set().union(*(sources_by_text[text] for text in prior_scored_words))
    old_embedded_words = set().union(*(sources_by_text[text] for text in prior_embedded_words))
    new_scored_words = set().union(*(sources_by_text[text] for text in shared_words))
    excluded_sources = old_sources | extended | shared | embedded | shifted | exact
    excluded_sources |= old_scored_words | old_embedded_words | new_scored_words
    pending_rows = [row for row in rows if sources_by_text[row['text_sha256']] - excluded_sources]
    embedded_scored = (match_old_scored_words(pending_rows)
                       if pending_rows and match_old_scored_words is not None else set())
    embedded_scored_sources = set().union(*(sources_by_text[text] for text in embedded_scored))
    excluded_sources |= embedded_scored_sources
    pending_rows = [row for row in pending_rows if sources_by_text[row['text_sha256']] - excluded_sources]
    reviewed_words = (match_reviewed_words(word_index, pending_rows)
                      if pending_rows and match_reviewed_words is not None else set())
    reviewed_word_sources = set().union(*(sources_by_text[text] for text in reviewed_words))
    excluded_sources |= reviewed_word_sources
    excluded = {key for key in frames if key[0] in excluded_sources}
    return excluded, {'prior_matching_prefixes': len(hits), 'duplicate_queue_prefixes': len(repeated),
                      'dialogues_with_old_scored_prefix': sorted(old_sources), 'dialogues_extending_old_text': sorted(extended),
                      'dialogues_matching_single_turn_excerpt_exactly': sorted(exact),
                      'dialogues_sharing_scored_prefix': sorted(shared),
                      'dialogues_containing_old_transcript': sorted(embedded),
                      'dialogues_sharing_shifted_scored_prefix_or_transcript': sorted(shifted),
                      'dialogues_with_old_scored_words': sorted(old_scored_words),
                      'dialogues_containing_old_transcript_words': sorted(old_embedded_words),
                      'dialogues_containing_old_scored_words': sorted(embedded_scored_sources),
                      'dialogues_overlapping_reviewed_bitod_words': sorted(reviewed_word_sources),
                      'dialogues_sharing_scored_words': sorted(new_scored_words)}


def check_review(review, queue_digest, frames, excluded):
    version = review.get('annotation_version')
    if review['queue_sha256'] != queue_digest or not isinstance(version, str) or not version.strip():
        raise ValueError('Annotations must identify the examined queue and labeling version')
    seen, counts = set(), Counter()
    confirmed_sources, labeled_sources = set(), set()
    disagreements = []
    for item in review['frames']:
        key = item['source_id'], item['turn']
        if key in seen or key not in frames or key in excluded or type(item['turn']) is not int:
            raise ValueError(f'Duplicate, excluded or unknown reviewed frame {key}')
        seen.add(key)
        transcript, addresses, _ = frames[key]
        if item['transcript_sha256'] != transcript:
            raise ValueError(f'The reviewed source transcript differs at {key}')
        if 'uncertain' in item:
            if not isinstance(item['uncertain'], str) or not item['uncertain'].strip():
                raise ValueError(f'An unresolved frame needs a brief reason at {key}')
            counts['unresolved'] += 1
            continue
        state = item['five_slot_state']
        sources = item['copy_source']
        if (not isinstance(state, dict) or not isinstance(sources, dict)
                or set(state) != set(SLOTS) or set(sources) != set(SLOTS[3:])
                or any(not isinstance(values, list) or any(not isinstance(v, str) or canonical(v) in NULLS for v in values)
                       for values in state.values())):
            raise ValueError(f'Expected five concrete or empty states and two source annotations at {key}')
        conflicts = []
        copy_total, explicit_address = 0, 0
        for endpoint, source in sources.items():
            if source is None:
                continue
            if (not isinstance(source, dict) or set(source) != {'slot', 'address'} or source['slot'] not in SLOTS[:3]
                    or not state[endpoint]):
                raise ValueError(f'Invalid COPY provenance for {endpoint} at {key}')
            address = source['address']
            if address is not None and (not isinstance(address, list) or len(address) != 2
                                        or any(type(v) is not int for v in address) or tuple(address) not in addresses
                                        or address[0] != SLOTS.index(source['slot'])):
                raise ValueError(f'COPY source must point to its original legal historical address at {key}')
            copy_total += 1
            if address is not None:
                explicit_address += 1
                logged_value = addresses[tuple(address)]
                if logged_value not in {canonical(v) for v in state[endpoint]}:
                    conflicts.append({'source_id': key[0], 'turn': key[1], 'endpoint': endpoint,
                                      'address': address, 'logged_value': logged_value})
        if conflicts:
            disagreements.extend(conflicts)
            counts['needs_value_review'] += 1
            continue
        counts['confirmed_copy_labels'] += copy_total
        counts['confirmed_copy_with_address'] += explicit_address
        counts['confirmed_frames'] += 1
        confirmed_sources.add(key[0])
        if copy_total:
            labeled_sources.add(key[0])
    return {'annotation_version': version, 'submitted_frames': len(seen),
            'confirmed_frames': counts['confirmed_frames'], 'confirmed_copy_labels': counts['confirmed_copy_labels'],
            'confirmed_copy_with_address': counts['confirmed_copy_with_address'],
            'confirmed_dialogues': len(confirmed_sources), 'copy_labeled_dialogues': len(labeled_sources),
            'unresolved_frames': counts['unresolved'], 'pending_frames': len(frames)-len(excluded)-len(seen),
            'frames_needing_value_review': counts['needs_value_review'], 'copy_value_disagreements': disagreements}


def run(args):
    original = intake.read(args.queue)
    fingerprint = sha(args.queue)
    with TemporaryDirectory(prefix='editclosure-dialmage-verify-') as folder:
        derived = Path(folder)/'queue.json'
        prepare_dialmage.run(SimpleNamespace(**{**vars(args), 'output': derived}))
        if sha(derived) != fingerprint:
            raise ValueError('The queue does not match the pinned DialMAGE source and original histories')
    old = intake.prior_index(args)
    prior = intake.verify_prior_index(old)
    frames = indexed(original)
    source = intake.read(args.dialmage)
    turns = {item['source_id']: tuple(t['text'] for t in source[item['source_id']]['log']) for item in original['cases']}
    reviewed = intake.public_lineage.read_reviewed_bitod()
    old_text = set().union(*(v[2] for v in old.values()),
                           intake.public_lineage.read_index(include_override_single_turns=False),
                           (record[0] for record in reviewed.values()))

    def match_prior(pending):
        matches = intake.prior_prefix_matches(args, pending)
        return matches | intake.reviewed_prefix_matches(reviewed, pending-matches, turns.values())

    excluded, overlap = overlap_receipts(frames, turns, old_text, match_prior,
                                         match_prior_words=lambda index, rows: intake.prior_word_matches(args, index, rows),
                                         match_reviewed_words=lambda index, rows: intake.reviewed_word_overlaps(
                                             index, rows, intake.public_lineage.read_reviewed_bitod_words()),
                                         match_old_scored_words=lambda rows: intake.contains_prior_scored_words(
                                             rows, intake.prior_scored_utterances(args, intake.original_sgd_schemas(args.sgd))),
                                         exact_derived_texts=intake.public_lineage.read_override_single_turns())
    if args.annotations is None:
        review = {'submitted_frames': 0, 'pending_frames': len(frames)-len(excluded)}
    else:
        returned = args.annotations.read_bytes()
        review = {'annotation_sha256': sha256(returned).hexdigest(),
                  **check_review(json.loads(returned), fingerprint, frames, excluded)}
    report = {'stage': 'dialmage_supplemental_annotation_review', 'source': sha(__file__), 'queue_sha256': fingerprint,
              'source_sha256': original['source_sha256'], 'prior_index': prior,
              **intake.reference_index_digests(), 'dialogues': original['dialogues'], 'frames': len(frames), **overlap,
              'excluded_frames': sorted(excluded), 'review': review, 'official_cohort_lock_created': False}
    atomic_json(args.output, report)
    print(len(frames), 'frames from the pinned source,', len(excluded), 'overlapping annotations excluded,', review, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('queue', 'dialmage', 'crosswoz', 'multiwoz', 'multiwoz21', 'sgd', 'spoken-train-dev', 'spoken-test', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--annotations', type=Path)
    run(cli.parse_args())
