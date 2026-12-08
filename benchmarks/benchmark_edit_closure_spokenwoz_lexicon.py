"""Fit the one-read portfolio with an exact prefix lexicon from its training fold."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_portfolio as study
from .edit_closure_copy_rank import fit_reranker
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import opening
from .results.edit_closure_spokenwoz_portfolio_20261125.name_coverage import lexicon


reader, guard = study.reader, study.guard
WORDS = re.compile(r'[^ ]+')
SLICES = {'full': lambda n: True, 'active': lambda n: n > 0,
          'multi_active': lambda n: n >= 2, 'empty': lambda n: not n}
ARMS = (*guard.ARMS, 'previous')


class ExactNames(reader.VenueEvidence):
    """Keep overlapping catalog names and their exact public token offsets."""

    def __init__(self, places, venue_counts):
        super().__init__(places, venue_counts)
        grouped = defaultdict(list)
        for name in sorted(places):
            words = tuple(name.split())
            if words:
                grouped[words[0]].append((words, name))
        self.grouped = {head: tuple(names) for head, names in grouped.items()}

    def catalog_matches(self, normalized):
        spans = tuple(WORDS.finditer(normalized))
        words = tuple(m[0] for m in spans)
        for start, word in enumerate(words):
            for phrase, name in self.grouped.get(word, ()):
                if words[start:start+len(phrase)] == phrase:
                    yield name, spans[start].start()


def support_audit(raw, ranked, q, clean, old, options, names):
    case = ranked.case
    upper = guard.ceiling(raw, case.worlds, case.fields, case.priors)
    compatible = tuple(w for w in case.worlds if opening(w) in (None, q))
    selected = guard.ceiling(raw, compatible, (q,), case.priors)
    if int(valid(clean, case.reference)) > selected[1] or selected[1] > upper[1]:
        raise ValueError('A plan exceeded its single-address support envelope')
    hits = []
    for past in old['audit']['active']:
        i = past['slot']
        values = case.reference[i]
        hits.append({'slot': i, 'previous_span': past['span'], 'span': bool(values.intersection(names)),
                     'previous_shortlist': past['portfolio'], 'shortlist': bool(values.intersection(options[i])),
                     'previous_literal': past['joint_literal_support'],
                     'literal': any(opening(w) is None and w.answer[i] in values for w in case.worlds)})
    return {'previous_best': old['audit']['best_address_upper'], 'best': upper, 'at_selected': selected, 'hits': hits}


def fold(train, held, extractor, parser, matched):
    fitted = reader.fit(train, extractor)
    joint = study.fit_masks(train, fitted['scaler'])
    ranker, pairs = fit_reranker([study.prepare(raw, extractor, fitted, joint, parser)[0] for raw in train],
                                 parser['trust'], guard.NOISE)
    records = []
    for raw in held:
        ranked, act, requests, options, names = study.prepare(raw, extractor, fitted, joint, parser)
        old = matched[raw.key]
        candidates = [list(q) for q in ranked.case.fields]
        reference = [sorted(values) for values in ranked.case.reference]
        if candidates != old['addresses'] or reference != old['reference']:
            raise ValueError('The matched cohort or original physical addresses changed')
        scores = guard.evaluate(ranked, (act, requests), ranker, parser['trust'])[1]
        q, clean = scores['fields']['closed'], scores['clean_selected']
        support = support_audit(raw, ranked, q, clean, old, options, names)
        if scores['scores']['closed'][0] > support['at_selected'][0]+1e-12:
            raise ValueError('The evaluated policy exceeded its own address envelope')
        records.append({'key': raw.key, 'active': old['active'], 'addresses': candidates, 'reference': reference,
                        'reads': scores['fields'], 'scores': {**scores['scores'], 'previous': old['scores']['closed']},
                        'clean': clean, 'support': support})
    return records, pairs


def summarize(rows):
    result = {}
    for name, accept in SLICES.items():
        subset = [r for r in rows if accept(r['active'])]
        scores = {k: np.asarray([r['scores'][k] for r in subset]) for k in ARMS}
        comparisons = [k for k in ARMS if k != 'closed']
        deltas = np.column_stack([scores['closed']-scores[k] for k in comparisons])
        deltas[np.abs(deltas) < 1e-12] = 0.
        counts, sums = reader.previous.independent_units([r['key'] for r in subset], deltas)
        paired = reader.previous.intervals(counts, sums)
        envelope = {k: (100*np.asarray([r['support'][k] for r in subset]).mean(axis=0)).tolist()
                    for k in ('previous_best', 'best', 'at_selected')}
        result[name] = {'frames': len(subset), 'dialogues': len(counts), 'envelopes_percent': envelope,
                        'percent': {k: (100*value.mean(axis=0)).tolist() for k, value in scores.items()},
                        'paired_pp': dict(zip(comparisons, paired.tolist(), strict=True))}
    hits = [{k: 0 for k in ('active', 'previous_span', 'span', 'previous_shortlist', 'shortlist', 'previous_literal', 'literal')}
            for _ in reader.SLOTS]
    for r in rows:
        for v in r['support']['hits']:
            slot = hits[v['slot']]
            slot['active'] += 1
            for k in slot.keys()-{'active'}:
                slot[k] += int(v[k])
    return {'panels': result, 'coverage': dict(zip(reader.SLOTS, hits, strict=True))}


def run(paths):
    old_freeze = paths.prior/'freeze.json'
    old = reader.read(old_freeze)
    roster_path = paths.split/'roster.json'
    reader_path = paths.reader_run/'freeze.json'
    input_lock = reader.read(reader_path)
    if (old['source'] != sha(study.__file__) or old['read_budget'] != 1 or old['noise'] != .25
            or input_lock['split'] != sha(roster_path) or input_lock['parser'] != sha(reader.PARSER)):
        raise ValueError('The original MPNet, development split or one-read protocol changed')
    parser = joblib.load(reader.PARSER)
    routes = parser['routes']
    rows = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(roster_path), parser))
    groups = [r.key[0] for r in rows]
    folds = tuple(GroupKFold(guard.FOLDS).split(rows, groups=groups))
    partitions = [{'fit': sorted({groups[i] for i in a}), 'held_out': sorted({groups[i] for i in b})} for a, b in folds]
    if len(rows) != input_lock['fit_frames_per_reader'] or partitions != old['folds']:
        raise ValueError('The vocabulary and readers must use the original supervision groups')
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    parts = [paths.prior/f'fold-{i}.json' for i in range(1, len(folds)+1)]
    atomic_json(lock, {'source': sha(__file__), 'catalog_source': sha(Path(__file__).parent/'edit_closure_route_evidence.py'),
                       'lexicon_source': sha(lexicon.__code__.co_filename), 'prior': sha(old_freeze),
                       'reader': sha(reader_path), 'split': sha(roster_path), 'folds': partitions,
                       'prior_folds': [sha(f) for f in parts], 'stage': 'grouped_training_development',
                       'read_budget': 1, 'noise': .25, 'ci_family': reader.previous.FAMILY})
    all_records = []
    for i, ((train, held), before) in enumerate(zip(folds, parts, strict=True), 1):
        baseline = reader.read(before)
        matched = {tuple(r['key']): r for r in baseline['records']}
        learned = lexicon(rows[j] for j in train)
        if baseline['freeze'] != sha(old_freeze) or set(matched) != {rows[j].key for j in held}:
            raise ValueError('Mismatched previous fold or open roster')
        names = routes['places'] | learned | set().union(*routes['vocab'])
        extractor = ExactNames(names, routes['vocab'])
        print('fit fold', i, len(train), 'frames and', len(learned), 'training names', flush=True)
        output, pairs = fold([rows[j] for j in train], [rows[j] for j in held], extractor, parser, matched)
        atomic_json(paths.output/f'fold-{i}.json', {'freeze': sha(lock), 'learned_names': sorted(learned),
                                                    'training_pairs': pairs, 'records': output})
        all_records.extend(output)
        print('sealed fold', i, len(output), 'frames and', pairs, 'ranking pairs', flush=True)
    result = summarize(all_records)
    atomic_json(paths.output/'results.json', {'freeze': sha(lock), 'records': len(all_records), **result})
    print(result, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('split', 'cache', 'reader_run', 'prior', 'output'):
        cli.add_argument('--'+arg.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
