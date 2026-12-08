"""Create a blind annotation queue for source-checked DialMAGE prefixes."""

from argparse import ArgumentParser
from pathlib import Path

from benchmarks.edit_closure_crosswoz import public_frames
from benchmarks.edit_closure_entities import SLOTS
from benchmarks.edit_closure_holdout_intake import prior_index
from benchmarks.results.edit_closure_paper_matrix_20261125.audit_public_alternatives import fingerprint, read
from benchmarks.results.edit_closure_public_source_extension_20261126.audit import identity, source_menu
from experiments.io import atomic_json, sha


RELEASE = '1035f0cf408a513192a08e7e830d2aac50dc74e13c424830b6cd986328a75160'


def run(args):
    if sha(args.dialmage) != RELEASE:
        raise ValueError('Expected the official checked DialMAGE release')
    prior = prior_index(args)
    known = set().union(*(p[2] for p in prior.values()))
    previous = set().union(*(p[1] for p in prior.values()))
    cases, seen = [], set()
    for key, native in sorted(read(args.dialmage).items()):
        transcript = fingerprint(t['text'] for t in native['log'])
        if identity(key) in previous or transcript in known or transcript in seen:
            continue
        turns, acts = [], {}
        for i, event in enumerate(native['log']):
            role = 'USER' if i % 2 == 0 else 'SYSTEM'
            turns.append({'turn_id': str(i), 'speaker': role, 'utterance': event['text']})
            acts[str(i)] = {'dialog_act': event['dialog_act']}
        raw = {'dialogue_id': key, 'turns': turns}
        eligible = tuple(public_frames(raw, acts))
        if not eligible:
            continue
        menus = source_menu(raw, acts)
        frames = []
        for t in eligible:
            okay, available = menus[t]
            if not okay or any(address[1] >= t for address in available):
                raise ValueError('An annotation prefix disagrees with the original causal history rules')
            frames.append({'turn': t, 'prefix': turns[:1+t], 'addresses': [{'field': [d, at], 'logged_value': value}
                                                     for (d, at), value in sorted(available.items())],
                           'five_slot_state': None, 'copy_source': None})
        cases.append({'source_id': key, 'transcript_sha256': transcript, 'frames': frames})
        seen.add(transcript)
    result = {'source': sha(__file__), 'stage': 'unlabeled_annotation_candidates', 'source_sha256': RELEASE,
              'slots': SLOTS, 'dialogues': len(cases), 'frames': sum(len(c['frames']) for c in cases), 'cases': cases,
              'check_corpora': {k: v[0] for k, v in prior.items()}}
    atomic_json(args.output, result)
    print(result['dialogues'], 'dialogues', result['frames'], 'unlabeled prefixes', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('dialmage', 'crosswoz', 'multiwoz', 'multiwoz21', 'sgd', 'spoken-train-dev', 'spoken-test', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
