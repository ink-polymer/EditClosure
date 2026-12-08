"""Reconstruct dialogue labels and score submitted terminal predictions under IID-25."""

from dataclasses import dataclass
from math import fsum
from pathlib import Path

import joblib

from experiments.io import sha
from . import edit_closure_holdout_intake as intake
from .edit_closure_crosswoz import to_dialogue
from .edit_closure_dialogue import read_split
from .edit_closure_entities import SLOTS, VENUES, log_fields, release_values


RATE = .25
RESULTS = Path(__file__).resolve().parent/'results'
PARSER = RESULTS/'edit_closure_complete_20261124/parser.joblib'
ENGLISH_FREEZE = RESULTS/'edit_closure_postread_source_20261125/history/freeze.json'


@dataclass(frozen=True)
class EnglishFrame:
    state: tuple
    sources: tuple
    earlier_fields: dict


@dataclass(frozen=True)
class SgdFrame:
    state: tuple
    domains: tuple
    fields: dict


def english_vocabulary():
    if sha(PARSER) != intake.read(ENGLISH_FREEZE)['parser']:
        raise ValueError('Unexpected English parser for the original replacement alphabet')
    return tuple(tuple(v) for v in joblib.load(PARSER)['routes']['vocab'])


def english_frames(raw, selected):
    result = {}
    for native_id, wanted in selected.items():
        dialogue, acts = to_dialogue(native_id, raw[native_id])
        earlier = {}
        for turn in dialogue['turns']:
            t = int(turn['turn_id'])
            if t in wanted:
                frame, = turn['frames']
                sources = {a['slot']: SLOTS.index(a['copy_from']) for a in frame['slots']}
                result[native_id, None, t] = EnglishFrame(release_values(turn),
                                                         tuple(sources.get(s, -1) for s in SLOTS[len(VENUES):]),
                                                         earlier.copy())
            earlier.update(((slot, t), val) for slot, val in log_fields(turn, acts[turn['turn_id']]))
    return result


def sgd_frames(dialogues, selected):
    result = {}
    for d in dialogues:
        wanted = selected.get(d.cluster, {})
        if not wanted:
            continue
        for t, turn in enumerate(d.turns):
            if (d.service, t) in wanted:
                # The locked read menu records the most recent publicly available
                # request for each field. Its turn is service-local.
                fields = {(i, at): d.domains[i].index(d.turns[at].earlier_call[d.slots[i]])
                          for i, at in wanted[d.service, t]}
                result[d.cluster, d.service, t] = SgdFrame(turn.reference, d.domains, fields)
    return result


def raw_references(args, frozen, cohorts=None):
    specs = intake.read(args.input)
    references = {}
    for group, report in frozen['intake']['groups'].items():
        if cohorts is not None and group not in cohorts:
            continue
        spec = specs[group]
        path = args.input.parent/spec['input']
        roster = report['roster']
        if intake.GROUPS[group] == 'sgd':
            selected = {r['native_id']: {(f['service'], f['turn']): f['addresses'] for f in r['frames']}
                        for r in roster}
            references[group] = sgd_frames(read_split(path, multi=True)[0], selected)
        else:
            selected = {r['native_id']: {f['turn'] for f in r['frames']} for r in roster}
            references[group] = english_frames(intake.read_english(path, spec.get('member')), selected)
    return references


def terminal_score(frame, branch, *, typed_refer=False):
    state = branch['state']
    if isinstance(frame, SgdFrame):
        if len(state) != len(frame.domains) or any(type(v) is not int or not 0 <= v < len(domain)
                                                 for v, domain in zip(state, frame.domains, strict=True)):
            raise ValueError('SGD terminal prediction is outside the original categorical state space')
        return (int(tuple(state) == frame.state),)

    plan = branch['plan']
    if len(state) != len(SLOTS) or any(not isinstance(v, str) for v in state) or len(plan) != len(SLOTS):
        raise ValueError('English terminal prediction must contain five resolved values and five plan entries')
    picked = []
    for i, entry in enumerate(plan):
        if entry is None or isinstance(entry, str):
            picked.append(-1)
        elif (isinstance(entry, list) and len(entry) == 2 and all(type(v) is int for v in entry)
              and tuple(entry) in frame.earlier_fields):
            picked.append(entry[0])
        elif (typed_refer and i >= len(VENUES) and isinstance(entry, dict) and entry.keys() == {'refer'}
              and type(entry['refer']) is int and 0 <= entry['refer'] < len(VENUES)):
            picked.append(entry['refer'])
        else:
            raise ValueError('English terminal plan refers to an unavailable historical address')
    state_exact = all(v in values for v, values in zip(state, frame.state, strict=True))
    source_correct = sum(true >= 0 and true == pred for true, pred in zip(frame.sources, picked[len(VENUES):], strict=True))
    return int(state_exact), source_correct


def observation(frame, address, vocab):
    if isinstance(frame, SgdFrame):
        alphabet = set(range(2, len(frame.domains[address[0]])))
        clean = frame.fields[address]
        if clean not in alphabet:
            raise ValueError('The factual SGD API value is outside its reportable alphabet')
    else:
        alphabet = set(vocab[address[0]])
        clean = frame.earlier_fields[address]
    if not alphabet:
        raise ValueError('The corruption alphabet is empty')
    return alphabet, clean


def checked_branches(frame, branches, alphabet, clean, *, typed_refer=False):
    unseen = alphabet | {clean}
    for branch in branches:
        responses = branch['responses']
        if not responses or any(type(v) is not type(clean) for v in responses):
            raise ValueError('A response branch is empty or has the wrong value type')
        values = set(responses)
        if len(values) != len(responses) or not values <= unseen:
            raise ValueError('A response is repeated or outside the frozen corruption alphabet')
        unseen.difference_update(values)
        yield values, terminal_score(frame, branch, typed_refer=typed_refer)
    if unseen:
        raise ValueError('An arm omitted one or more factual or corrupted responses')


def score_arm(frame, address, branches, vocab, *, typed_refer=False):
    alphabet, clean = observation(frame, address, vocab)
    weighted = []
    for values, points in checked_branches(frame, branches, alphabet, clean, typed_refer=typed_refer):
        mass = RATE*len(values & alphabet)/len(alphabet) + (1.-RATE)*(clean in values)
        weighted.append(tuple(mass*m for m in points))
    return [fsum(values) for values in zip(*weighted, strict=True)]


def sgd_outcomes(frame, address, branches):
    alphabet, clean = observation(frame, address, ())
    outcomes = [0]*len(frame.domains[address[0]])
    for values, (hit,) in checked_branches(frame, branches, alphabet, clean):
        for v in values:
            outcomes[v] = hit
    return outcomes, clean
