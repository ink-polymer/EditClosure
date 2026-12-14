"""Check whether training names recover verbatim spans dropped by the opener."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib

from benchmarks import benchmark_edit_closure_spokenwoz_portfolio as experiment
from benchmarks.edit_closure_entities import canonical
from benchmarks.edit_closure_open_spans import visible_prefix
from experiments.io import atomic_json, sha


reader = experiment.reader


def lexicon(rows):
    names = set()
    for raw in rows:
        for values in raw.turn.reference:
            names.update(v for v in values if v)
    return names


def lookup(names):
    terms = defaultdict(set)
    for name in names:
        words = tuple(name.split())
        terms[words[0]].add(words)
    return terms


def occurrences(lines, terms):
    answer = set()
    for line in lines:
        words = tuple(canonical(line).split())
        for pos, word in enumerate(words):
            for name in terms.get(word, ()):
                if words[pos:pos+len(name)] == name:
                    answer.add(' '.join(name))
    return answer


def run(paths):
    lock = paths.run/'freeze.json'
    freeze = reader.read(lock)
    if freeze['source'] != sha(experiment.__file__) or freeze['stage'] != 'grouped_crossfit_training_development':
        raise ValueError('Unexpected grouped development run')
    roster = reader.read(paths.split/'roster.json')
    parser = joblib.load(reader.PARSER)
    routes = parser['routes']
    corpus = list(reader.corpus(paths.split, paths.cache, 'fit', roster, parser))
    counts = [Counter() for _ in reader.SLOTS]
    receipts = []
    seen = set()
    for i, fold in enumerate(freeze['folds'], 1):
        fit = set(fold['fit'])
        held = set(fold['held_out'])
        if fit & held or held & seen:
            raise ValueError('Training and scored dialogue groups overlap')
        seen.update(held)
        vocabulary = lexicon(r for r in corpus if r.key[0] in fit)
        terms = lookup(vocabulary | routes['places'] | set().union(*routes['vocab']))
        previous = reader.VenueEvidence(routes['places'], routes['vocab'])
        old = {tuple(r['key']): r for r in reader.read(paths.run/f'fold-{i}.json')['records']}
        for r in (item for item in corpus if item.key[0] in held):
            prefix = visible_prefix(r.dialogue, r.turn.timestamp)
            names, _ = previous.features(prefix)
            paid = {s['slot']: s for s in old.pop(r.key)['audit']['active']}
            candidates = occurrences((line for _, _, line in prefix), terms)
            for slot, audit in paid.items():
                gold = r.turn.reference[slot]
                span = bool(gold.intersection(names))
                if span != audit['span']:
                    raise ValueError('Changed baseline spans during coverage recheck')
                found = bool(gold.intersection(candidates))
                counts[slot].update({'active': 1, 'verbatim': int(audit['verbatim']), 'old_span': int(span),
                                     'expanded_span': int(span or found), 'recovered': int(found and not span),
                                     'verbatim_missing_in_training_lexicon': int(audit['verbatim'] and not span and not found)})
        if old:
            raise ValueError('Coverage run dropped prior score rows')
        receipts.append({'fold': i, 'fit_dialogues': len(fit), 'held_dialogues': len(held), 'learned_names': len(vocabulary)})
    if len(seen) != 225:
        raise ValueError('The fixed dialogue roster is incomplete')
    result = dict(zip(reader.SLOTS, counts, strict=True))
    atomic_json(paths.output, {'stage': 'candidate_coverage_only', 'grouped_run': sha(lock), 'folds': receipts,
                               'counts': result, 'source': sha(__file__)})
    print(result, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('run', 'split', 'cache', 'output'):
        cli.add_argument('--'+arg, type=Path, required=True)
    run(cli.parse_args())
