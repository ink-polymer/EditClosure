"""Freeze route evidence from training and evaluate closed shared-field writes on development."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_attribute_reference as attribute
from benchmarks import edit_closure_confirmed_single_offer as single
from benchmarks import edit_closure_paid_route_joint as joint
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import SLOTS, log_fields, release_values
from benchmarks.edit_closure_open_replan import materialize
from experiments.io import atomic_json, sha
from . import english_single_offer_replay as prior


RUN, JOIN, PREV = prior.RUN, prior.JOIN, prior.PREV
PAID_REPLAY = prior.PAID_REPLAY
BASE = prior.BASE.parent/'attribute-reference'


def audit(paths, extractor):
    pinned = joblib.load(paths.reference)['rows']['train']
    if len(pinned) != 1834 or len({r['key'] for r in pinned}) != len(pinned):
        raise ValueError('The English training roster changed')
    raw, acts, _ = read_split(paths.data, 'train')
    dialogues = {d['dialogue_id']: d for d in raw}
    evidence = []
    for row in pinned:
        d, t = key = row['key']
        dialogue = dialogues[d]
        turn = dialogue['turns'][t]
        sources = {s['slot']: s['copy_from'] for s in turn['frames'][0]['slots']}
        gold = release_values(turn)
        anchors, _ = joint.route_fields(JOIN.visible_prefix(dialogue, t), row['fields'], extractor)
        for address, proof in anchors.items():
            role, stamp = address
            actual = dict(log_fields(dialogue['turns'][stamp], acts[d][str(stamp)]))[role]
            target = sources.get(SLOTS[proof.endpoint])
            supported = (actual == proof.name and proof.name in gold[role] and proof.name in gold[proof.endpoint]
                         and target in (None, SLOTS[role]))
            evidence.append({'key': key, 'read': address, 'name': proof.name, 'observed': actual, 'source': target,
                             'endpoint': proof.endpoint, 'supported': supported})
    return evidence


def points(plan, paid, value, case):
    state = plan.render(materialize(plan.world, paid, value))
    exact = all(v in ref for v, ref in zip(state, case.reference, strict=True))
    copies = sum(s >= 0 and JOIN.signature(a) == s for s, a in zip(case.sources, plan.world.plan[3:], strict=True))
    return exact, copies


def replay(frame, public, prefix, section, messages, index, context, models, inherited, proposed):
    case = frame.case
    paid = case.fields[index]
    actual = case.hidden[paid]
    allowed = set(case.priors[paid][0])
    _, branches = PREV.read_scenarios(frame, public, prefix, section, messages, index, context, models)
    seen, gains = set(), Counter()
    before, after = np.zeros(2), np.zeros(2)
    for event, plans in branches:
        for value in RUN.response_values(event):
            if value in seen:
                raise ValueError('Duplicate one-read response')
            seen.add(value)
            original = inherited.apply(event, value, plans['candidate'])
            revised = proposed.apply(event, value, original)
            old, new = (points(plan, paid, value, case) for plan in (original, revised))
            weight = .75*(value == actual) + .25*(value in allowed)/len(allowed)
            before += weight*np.asarray(old)
            after += weight*np.asarray(new)
            if revised != original:
                gains[(*old, *new, value == actual)] += weight
    if seen != allowed | {actual}:
        raise ValueError('The replay did not cover the original response law')
    return before, after.tolist(), [{'before': [a, b], 'after': [c, d], 'clean': clean, 'weight': weight}
                                    for (a, b, c, d, clean), weight in sorted(gains.items())]


def verify(paths, models, parent, candidate, section, raw, frames, rows, release):
    changed = {tuple(r['key']): r for r in rows if r['changes']}
    if not changed:
        return 0
    checked = len(changed)
    if section == 'metadata':
        dense, _, _ = RUN.trippy.encode(raw, paths.weights, paths.cache/'alias-dev', models.fitted[0]['weight_sha'])
    else:
        texts, digest = RUN.trippy.text_bundle(raw)
        dense, _ = RUN.trippy.cached(paths.features/'embeddings', 'val', texts, digest, models.fitted[0]['weight_sha'])
    embeddings = {(d, t): v for (d, t, _, _), v in zip(RUN.raw_text(raw), dense, strict=True)}
    dialogues = {d['dialogue_id']: d for d in raw}
    for frame in frames:
        d, t = key = frame.case.dialogue, frame.case.turn
        result = changed.pop(key, None)
        if result is None:
            continue
        original_id = d.split(':', 1)[1]
        prefix = JOIN.visible_prefix(dialogues[d], t)
        messages = release[original_id]['messages'][:t] if section == 'metadata' else ()
        args = frame, frame, prefix, embeddings[key], section, messages, models
        before = RUN.predict(*args, candidate=parent)
        after = RUN.predict(*args, candidate=candidate)
        for name, old in before['arms'].items():
            current = after['arms'][name]
            if old['reads'] != current['reads'] or (name not in PREV.NATIVE_ARMS and old != current):
                raise ValueError('A paid address or independent comparator changed')
        paid, = after['arms']['candidate']['reads']
        masked = PREV.public_mutation(frame, paid)
        if after['arms']['candidate'] != RUN.predict(masked, masked, *args[2:], candidate=candidate)['arms']['candidate']:
            raise ValueError('A hidden field or reference affected the joint write')
        truth = PREV.scoring.english_frames(release, {original_id: {t}})[original_id, None, t]
        actual = PAID_REPLAY.replay.grounded.native_scores(after, section, frame, truth)
        for method, native in zip(prior.previous.ARMS, PREV.NATIVE_ARMS, strict=True):
            np.testing.assert_allclose(actual[native], PAID_REPLAY.points(result, method), atol=PREV.EPS, rtol=0.)
    if changed:
        raise ValueError('A changed frame was not replayed')
    return checked


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new evaluation directory')
    models, guarded = prior.previous.guarded.load_models(paths)
    receipt, development = BASE/'freeze.json', BASE/'development.json'
    base, old = RUN.intake.read(receipt), RUN.intake.read(development)
    if (base['source'] != sha(attribute.__file__) or old['freeze'] != sha(receipt)
            or old['stage'] != 'attribute_reference_development'
            or base['roles'] != list(attribute.training_roles(base['training']['records']))):
        raise ValueError('Expected the frozen attribute-reference decoder')
    parent = attribute.Candidate(single.Candidate(prior.previous.accepted.Candidate(guarded)), guarded.catalog, tuple(base['roles']))
    training = audit(paths, models.route[0])
    blocked = frozenset((r['read'][0], r['name']) for r in training if not r['supported'])
    proposed = joint.Candidate(parent, blocked)
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'stage': 'paid_route_joint_training_audit', 'source': sha(joint.__file__), 'driver': sha(__file__),
                       'parent': sha(receipt), 'training_records': training, 'blocked': sorted(blocked),
                       'training_release': sha(paths.data/'train.json.zip'), 'training_roster': sha(paths.reference),
                       'read_budget': 1, 'noise': .25})
    print('training anchors', len(training), 'blocked names', len(blocked), flush=True)

    choices = RUN.intake.read(PREV.SELECTIONS)['groups']
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    parser, _, _, selector, reader = models.fitted[:5]
    family = old['family'] + 2*len(old['groups'])*len(PREV.CONTROLS)
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        saved = {tuple(r['key']): r for r in old['groups'][section]['records']}
        selected = {tuple(r['key']): r for r in choices[section]['records']}
        dialogues = {d['dialogue_id']: d for d in raw}
        rows = []
        for frame in frames:
            case = frame.case
            d, t = key = case.dialogue, case.turn
            previous, original = saved.pop(key), selected.pop(key)
            addresses = {m: original['choices'][reader] for m, reader in PAID_REPLAY.READERS.items()}
            if list(case.fields[addresses['candidate']]) != previous['read'] or [list(q) for q in case.fields] != original['legal']:
                raise ValueError('The original read choice or legal menu changed')
            prefix = JOIN.visible_prefix(dialogues[d], t)
            anchors, lines = joint.route_fields(prefix, case.fields, models.route[0], blocked)
            needed = sorted({i for i in addresses.values() if case.fields[i] in anchors})
            replays = {}
            if needed:
                public = parent.public_frame(frame)
                context = PREV.COMBO.context(public, prefix, section, models)
                messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                chosen, edits = parent.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
                if chosen != addresses['candidate']:
                    raise ValueError('The candidate changed the paid address')
                for i in needed:
                    replays[i] = replay(frame, public, prefix, section, messages, i, context, models, edits, joint.Edits(anchors, lines))
            scores = {m: PAID_REPLAY.points(previous, m) for m in addresses}
            changes = {}
            for method, i in addresses.items():
                if i in replays:
                    before, updated, change = replays[i]
                    np.testing.assert_allclose(before, scores[method], rtol=0., atol=PREV.EPS)
                    scores[method] = updated
                    if change:
                        changes[method] = change
            controls = dict(previous['controls'], parent=previous['candidate'], shared_ec2=scores['shared_ec2'], shared_mi=scores['shared_mi'])
            rows.append({'key': key, 'read': previous['read'], 'endpoints': previous['endpoints'], 'candidate': scores['candidate'],
                         'controls': controls, 'changes': changes})
        if saved or selected:
            raise ValueError('The original development roster changed')
        summary = PREV.summarize(rows, family)
        summary['native_verified'] = verify(paths, models, parent, proposed, section, raw, frames, rows, release)
        print(section, summary, flush=True)
        groups[section] = {'summary': summary, 'records': rows}
    atomic_json(paths.output/'development.json', {'stage': 'paid_route_joint_development', 'freeze': sha(lock),
                                                  'parent': sha(development), 'family': family, 'groups': groups})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    run(parser.parse_args())
