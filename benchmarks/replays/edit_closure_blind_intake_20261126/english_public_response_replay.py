"""Audit public one-field hypotheses on training and replay the old development views."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_english_venue_guard as guard
from benchmarks import edit_closure_public_response_recovery as recovery
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import log_fields
from experiments.io import atomic_json, sha
from . import english_paid_route_joint_replay as joint
from .audit_paid_venue_held_names import fold


RUN, JOIN, PREV = joint.RUN, joint.JOIN, joint.PREV
ARCHIVE = guard.RESULTS/'explicit-venue-offer'/'development.json'


def supported_roles(counts):
    return tuple(role for role in range(3) if counts['held_names'][role]['verified']
                 and not counts['held_names'][role]['factual_conflicts']
                 and not counts['full_catalog'][role]['factual_conflicts'])


def training(paths, catalog, vocabulary):
    roster = joblib.load(paths.reference)['rows']['train']
    if len(roster) != 1834 or len({r['key'] for r in roster}) != 1834:
        raise ValueError('The original English training roster changed')
    raw, acts, _ = read_split(paths.data, 'train')
    dialogues = {d['dialogue_id']: d for d in raw}
    confirm = recovery.guarded.confirmation.Candidate
    catalogs = [catalog, *(confirm.load(None, tuple(frozenset(n for n in names if fold(n) != i)
                                                   for names in vocabulary)).catalog for i in range(4))]
    counts = {kind: [Counter(verified=0, proposals=0, factual_conflicts=0) for _ in range(3)]
              for kind in ('full_catalog', 'held_names')}
    distinct = {kind: [set() for _ in range(3)] for kind in counts}
    for row in roster:
        d, t = row['key']
        dialogue = dialogues[d]
        prefix = JOIN.visible_prefix(dialogue, t)
        values = {q: dict(log_fields(dialogue['turns'][q[1]], acts[d][str(q[1])]))[q[0]] for q in row['fields']}
        for i, table in enumerate(catalogs):
            kind = 'held_names' if i else 'full_catalog'
            allowed = (q for q, v in values.items() if not i or fold(v) == i-1)
            for (role, stamp), proof in recovery.public_proofs(prefix, allowed, table).items():
                actual = values[role, stamp]
                correct = proof.name == actual
                counts[kind][role].update(proposals=1, verified=correct,
                                          factual_conflicts=recovery.contradicted(proof, role, actual))
                if correct:
                    distinct[kind][role].add((d, stamp))
    for kind, roles in counts.items():
        for role, count in enumerate(roles):
            count['verified_unique_addresses'] = len(distinct[kind][role])
    return counts


def paired(frame, public, prefix, section, messages, index, context, models, parent, candidate):
    case = frame.case
    paid = case.fields[index]
    actual, alphabet = case.hidden[paid], set(case.priors[paid][0])
    _, scenarios = PREV.read_scenarios(frame, public, prefix, section, messages, index, context, models)
    scores = np.zeros((2, 2))
    changes, seen = Counter(), set()
    for event, variants in scenarios:
        for response in RUN.response_values(event):
            if response in seen:
                raise ValueError('A single-read response was replayed twice')
            seen.add(response)
            before = parent.apply(event, response, variants['candidate'])
            after = candidate.apply(event, response, variants['candidate'])
            old, new = (joint.points(plan, paid, response, case) for plan in (before, after))
            mass = .25*(response in alphabet)/len(alphabet)+.75*(response == actual)
            scores += mass*np.asarray([old, new])
            if before != after:
                changes[(*old, *new, response == actual)] += mass
    if seen != alphabet | {actual}:
        raise ValueError('A single-read response is missing')
    return scores[0], scores[1].tolist(), [{'before': [a, b], 'after': [c, d], 'clean': factual, 'weight': mass}
                                         for (a, b, c, d, factual), mass in sorted(changes.items())]


def evaluate(paths, models, parent, candidate, cohort, choices, section, raw, frames, release, family):
    baseline = {tuple(row['key']): row for row in cohort['records']}
    locked = {tuple(row['key']): row for row in choices['records']}
    dialogues = {d['dialogue_id']: d for d in raw}
    records = []
    for frame in frames:
        case = frame.case
        key = d, t = case.dialogue, case.turn
        before, reads = baseline.pop(key), locked.pop(key)
        addresses = {m: reads['choices'][label] for m, label in joint.PAID_REPLAY.READERS.items()}
        if [list(q) for q in case.fields] != reads['legal'] or list(case.fields[addresses['candidate']]) != before['read']:
            raise ValueError(f'An original one-read choice changed at {key}')
        scores = {m: joint.PAID_REPLAY.points(before, m) for m in addresses}
        prefix = JOIN.visible_prefix(dialogues[d], t)
        proofs = recovery.public_proofs(prefix, (case.fields[i] for i in set(addresses.values())
                                                if case.fields[i][0] in candidate.roles), candidate.catalog)
        trials = {}
        if proofs:
            public = parent.public_frame(frame)
            messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            context = PREV.COMBO.context(public, prefix, section, models)
            index, edits = candidate.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
            if index != addresses['candidate'] or not isinstance(edits, recovery.Edits):
                raise ValueError('The candidate changed the paid address or public proof')
            for i in set(addresses.values()):
                if case.fields[i] in proofs:
                    trials[i] = paired(frame, public, prefix, section, messages, i, context, models, edits.parent, edits)
        changes = {}
        for method, i in addresses.items():
            if i not in trials:
                continue
            old, revised, altered = trials[i]
            np.testing.assert_allclose(old, scores[method], rtol=0., atol=PREV.EPS)
            scores[method] = revised
            if altered:
                changes[method] = altered
        controls = dict(before['controls'], parent=before['candidate'], shared_ec2=scores['shared_ec2'], shared_mi=scores['shared_mi'])
        records.append({'key': key, 'read': before['read'], 'endpoints': before['endpoints'], 'candidate': scores['candidate'],
                        'controls': controls, 'changes': changes})
    if baseline or locked:
        raise ValueError('The original development roster changed')
    summary = PREV.summarize(records, family)
    summary['native_verified'] = joint.verify(paths, models, parent, candidate, section, raw, frames, records, release)
    return {'summary': summary, 'records': records}


def run(paths):
    identity = guard.identities(guard.OFFER_MODE)
    models, frozen = guard.load_models(paths)
    parent = guard.single.Candidate(guard.accepted.Candidate(frozen))
    parent = guard.attribute.Candidate(parent, frozen.catalog, tuple(identity[guard.ATTRIBUTE_MODE]['roles']))
    parent = guard.joint.Candidate(parent, frozenset(map(tuple, identity[guard.JOINT_MODE]['blocked'])))
    parent = guard.offer.Candidate(parent, frozen.catalog, frozenset(identity[guard.OFFER_MODE]['roles']))
    archive = RUN.intake.read(ARCHIVE)
    if archive['freeze'] != identity[guard.OFFER_MODE]['freeze']:
        raise ValueError('The original predictor changed before recovery')
    counts = training(paths, frozen.catalog, models.route[0].venue_names)
    roles = supported_roles(counts)
    if not roles:
        raise ValueError('The public witness did not pass the original training audit')
    print('training', roles, counts, flush=True)
    paths.output.mkdir()
    sealed = paths.output/'freeze.json'
    atomic_json(sealed, {'stage': 'public_response_training_audit', 'source': sha(recovery.__file__), 'driver': sha(__file__),
                         'read_budget': 1, 'noise': .25, 'training_roster': sha(paths.reference),
                         'training_release': sha(paths.data/'train.json.zip'), 'parent': archive['freeze'],
                         'roles': roles, 'counts': counts})
    candidate = recovery.Candidate(parent, frozen.catalog, roles)
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    choices = RUN.intake.read(PREV.SELECTIONS)['groups']
    family = archive['family'] + 2*len(archive['groups'])*len(PREV.CONTROLS)
    parser, _, _, selector, reader = models.fitted[:5]
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        groups[section] = evaluate(paths, models, parent, candidate, archive['groups'][section], choices[section],
                                   section, raw, frames, release, family)
        print(section, groups[section]['summary'], flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'public_response_development', 'freeze': sha(sealed),
                                                  'family': family, 'parent': sha(ARCHIVE), 'groups': groups})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    run(parser.parse_args())
