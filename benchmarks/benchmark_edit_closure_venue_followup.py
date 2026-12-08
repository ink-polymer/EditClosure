"""Replan static venue slots from named public follow-up questions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_relative_venue as prior
from . import edit_closure_open_venue_followup as open_venue
from .edit_closure_entities import canonical
from .edit_closure_venue_evidence import OFFER


ARMS = ('confirmed_offer', 'named_followup', 'open_followup', 'open_after_paid')
ATTRIBUTES = re.compile(r'\b(?:address|location|located|phone|telephone|rating|rated|price|cost|hours|hours of operation|'
                        r'open(?:ing)? (?:time|hours)|close(?:s|d)?(?: at)?|menu|facilities|ticket prices?)\b', re.I)
QUESTION = re.compile(r'\b(?:what|where|when|how much|could you|can you|do you know|please (?:tell|check|give)|'
                      r'does|is the|is it|are there)\b', re.I)
NEW_SEARCH = re.compile(r'\b(?:find|look for|looking for|recommend|suggest|any other|another|different|instead)\b', re.I)
NEGATION = re.compile(r"\b(?:no|not|don't|do not|rather than|instead of|not interested)\b", re.I)
CLAUSE = re.compile(r'(?<!\d)\.(?!\d)|[;!?]')


def followups(prefix, extractor, *, open_names=False):
    """Maintain only explicit, typed choices in the causal prefix."""
    offered = [set() for _ in range(3)]
    accepted = [None] * 3
    public_offers = []
    task = None
    for stamp, user, line in prefix:
        for utterance in CLAUSE.split(line):
            typed = prior.previous.typed_mentions(extractor, utterance)
            if not user:
                if OFFER.search(utterance):
                    for i, names in enumerate(typed):
                        if names:
                            offered[i] = names
                    if open_names:
                        kinds = open_venue.venue_types(utterance)
                        hint = next(iter(kinds)) if len(kinds) == 1 else task if not kinds else None
                        public_offers.append((canonical(utterance), hint))
                continue

            if prior.directed.TAXI.search(utterance) or prior.directed.witness.CAR.search(utterance):
                continue
            relation = prior.RELATION.search(utterance)
            search = NEW_SEARCH.search(utterance)
            negative = bool(NEGATION.search(utterance))
            text = canonical(utterance)
            target_clause = utterance[:relation.start()] if relation else utterance
            if open_names and (prior.REQUEST.search(target_clause) or QUESTION.search(target_clause)):
                kinds = open_venue.venue_types(target_clause)
                if kinds:
                    task = next(iter(kinds)) if len(kinds) == 1 else None
            for i, names in enumerate(typed):
                if accepted[i] is None:
                    continue
                _, name, _ = accepted[i]
                if ((negative and prior.text.witness.contains(text, name))
                        or (not relation and names - {name})
                        or (search and prior.KINDS[i].search(target_clause))):
                    accepted[i] = None

            if (not (negative or relation or search) and sum(map(len, typed)) == 1
                    and ATTRIBUTES.search(utterance) and QUESTION.search(utterance)):
                slot = next(i for i, names in enumerate(typed) if names)
                name = next(iter(typed[slot]))
                accepted[slot] = stamp, name, offered[slot] == {name}
            elif open_names:
                grounded = set()
                for clause in utterance.split(','):
                    if (QUESTION.search(clause) and not (NEGATION.search(clause) or NEW_SEARCH.search(clause)
                                                        or prior.RELATION.search(clause))):
                        hit = open_venue.match_object(clause, public_offers, extractor, prior.history.positive_mention)
                        if hit is not None:
                            grounded.add(hit)
                if len(grounded) == 1:
                    slot, name = next(iter(grounded))
                    accepted[slot] = stamp, name, True

    return tuple(tuple(item[:2] if item and (item[2] or not require_offer) else None
                       for item in accepted) for require_offer in (True, False))


def candidates(prefix, extractor):
    explicit = prior.previous.commitments(prefix, extractor, True)
    known = followups(prefix, extractor)
    _, expanded = followups(prefix, extractor, open_names=True)
    return tuple(tuple(item if item and (old is None or item[0] > old[0]) else None
                       for item, old in zip(arm, explicit, strict=True)) for arm in (*known, expanded, expanded))


def after_paid(row, world, choices):
    """Allow strictly newer public confirmations to replace stale venue bindings."""
    base = prior.previous.post.bindings(row, world)
    symbols = prior.public.output_function(base, row)
    places = tuple((item[1], item[1]) if item and item[0] > row.field[1] and symbols[i] is None else base[i]
                   for i, item in enumerate(choices))
    if places == base[:3]:
        return world
    revised = prior.public.closed(row, (*places, *base[3:]))
    if revised is None or revised.plan[3:] != world.plan[3:] or revised.answer[3:] != world.answer[3:]:
        raise ValueError('Replacing an older venue binding changed closure or an endpoint')
    return revised


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    choices = candidates(prefix, original)
    before, oracle = np.zeros(2), np.zeros(2)
    scores = np.zeros((len(ARMS), 2))
    edits = np.zeros(len(ARMS))
    clean = None
    for row, world in prior.branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
        control = prior.public.values(row, world, sources)
        proposals = [prior.previous.patch(row, world, arm, fields, prefix, turn) if any(arm) else world
                     for arm in choices]
        proposals[-1] = after_paid(row, proposals[-1], choices[-1])
        measured = np.asarray([prior.public.values(row, proposal, sources) for proposal in proposals])
        np.testing.assert_allclose(measured[:, 1], control[1], rtol=0., atol=1e-12)
        before += control
        scores += measured
        oracle += np.maximum(control, measured.max(axis=0))
        edits += row.weight * np.asarray([p.answer != world.answer or p.plan != world.plan for p in proposals])
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean observation')
            clean = [list(prior.venue.mistakes(row, w)) for w in (world, *proposals)]
    if clean is None:
        raise ValueError('Missing clean observation')
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(address),
            'baseline': before.tolist(), 'scores': scores.tolist(), 'oracle': oracle.tolist(), 'edited': edits.tolist(),
            'clean': clean, 'proposals': choices}


def run(paths):
    base, folded = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.training))
    if (base['implementation'] != sha(prior.previous.__file__) or base['reference'] != sha(paths.reference)
            or base['training'] != sha(paths.training) or folded['implementation'] != sha(prior.cross.__file__)
            or folded['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the archived frozen venue baseline and supervision')
    parser, *_ = prior.public.expanded.models(paths.artifact)
    original = prior.text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    references = joblib.load(paths.reference)['rows']
    archive = prior.text.old
    train = {d['dialogue_id']: d for d in archive.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*archive.read_split(paths.data, 'val')[0], *archive.masked_development(paths.data)[0])}
    if {prior.cross.source(k) for k in train} & {prior.cross.source(k) for k in dev}:
        raise ValueError('Training and development sources overlap')
    saved = {r['key']: r for r in references['train']}
    batch = list(prior.support.prepare(prior.support.repair.fitting.fitting_rows(paths), train, saved, original, rankers))
    if {r.key for r, *_ in batch} != saved.keys() or len(batch) != folded['training_frames']:
        raise ValueError('The original training roster changed')
    fitted, extractor, heads, folds, upstream = prior.cross.upstream_frames(batch, train)
    models, n, pos = prior.support.fit(fitted)
    if (n, pos, folds, upstream) != (folded['training_names'], folded['training_positive'], folded['folds'], folded['upstream']):
        raise ValueError('The original name supervision changed')

    saved = {r['key']: r for r in references['val']}
    archived = {tuple(r['key']): r for r in base['records']}
    rows = []
    for frame, sources in prior.venue.join.compile_rows(paths):
        key, stamp = frame.key
        prefix = prior.directed.visible_prefix(dev[key], stamp)
        receipt = score(frame, sources, prefix, saved.pop(frame.key), original, rankers, extractor, heads, models['public_history'])
        old = archived.pop(frame.key)
        if any(receipt[k] != old[k] for k in ('key', 'section', 'read', 'endpoints')) or receipt['clean'][0] != old['clean'][-1]:
            raise ValueError('The archived baseline changed')
        np.testing.assert_allclose(receipt['baseline'], old['values'][-1], rtol=0., atol=1e-12)
        rows.append(receipt)
    if saved or archived:
        raise ValueError('Missing development decision frame')
    atomic_json(paths.output, {'records': rows, 'arms': ARMS, 'implementation': sha(__file__),
                               'open_implementation': sha(open_venue.__file__),
                               'branch_implementation': sha(prior.__file__), 'baseline': sha(paths.baseline),
                               'training': sha(paths.training), 'reference': sha(paths.reference), 'training_frames': len(batch),
                               'training_names': n, 'training_positive': pos})
    print('Matched baseline on', len(rows), 'frames', dict(Counter(r['section'] for r in rows)), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                'venues', 'reference', 'baseline', 'training', 'output'):
        cli.add_argument('--' + key.replace('_', '-'), dest=key, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
