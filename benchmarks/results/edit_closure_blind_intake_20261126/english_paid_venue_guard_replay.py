"""Re-score the exact single-read response law with a compatible-name veto."""

from argparse import ArgumentParser
from collections import Counter
from math import fsum
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_paid_venue_read_guard as guard
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import log_fields
from benchmarks.edit_closure_open_replan import materialize
from benchmarks.results.edit_closure_blind_intake_20261126 import audit_paid_venue_held_names as held
from benchmarks.results.edit_closure_blind_intake_20261126 import english_paid_venue_replay as replay
from experiments.io import atomic_json, sha


RUN, JOIN, PREV = replay.RUN, replay.JOIN, replay.PREV
BASE = replay.HERE/'paid-venue-confirmation'
ARMS = ('candidate', 'shared_ec2', 'shared_mi')
READERS = dict(zip(ARMS, ('guarded_copy', 'ec2', 'mi'), strict=True))


def audit_names(paths, vocab):
    frames = joblib.load(paths.reference)['rows']['train']
    if len(frames) != 1834 or len({r['key'] for r in frames}) != 1834:
        raise ValueError('Use the original training roster')
    raw, acts, _ = read_split(paths.data, 'train')
    dialogues = {r['dialogue_id']: r for r in raw}
    catalogs = [guard.Candidate.load(None, tuple(frozenset(n for n in names if held.fold(n) != i)
                                                 for names in vocab)).catalog for i in range(4)]
    outcomes, vetoed, cases = Counter(), Counter(), []
    for row in frames:
        d, t = row['key']
        role, stamp = address = row['fields'][row['controls']['frozen']]
        dialogue = dialogues[d]
        history = dialogue['turns'][stamp]
        actual = dict(log_fields(history, acts[d][str(stamp)]))[role]
        if actual not in vocab[role]:
            continue
        catalog = catalogs[held.fold(actual)]
        prefix = JOIN.visible_prefix(dialogue, t)
        proof = guard.confirmation.public_confirmations(prefix, (address,), catalog).get(address)
        if proof is None or guard.confirmation.clause_names(history['utterance'], catalog[role]):
            continue
        outcomes.update({'open_proposals': 1, 'correct_paid_value': proof.name == actual})
        if proof.intervenes(actual):
            outcomes['prior_would_override_factual_read'] += 1
            cases.append({'key': (d, t), 'field': address, 'actual': actual, 'proof': proof})
            if guard.protect(actual, proof.name, role):
                vetoed[actual, proof.name] += 1
            else:
                outcomes['guarded_would_override_factual_read'] += 1
    outcomes.setdefault('guarded_would_override_factual_read', 0)
    return {'frames': len(frames), 'counts': dict(outcomes),
            'vetoed': [{'actual': a, 'proposed': b, 'count': n} for (a, b), n in sorted(vetoed.items())]}, cases


def audit_closed_reads(paths, models, parent, risk_cases):
    """Observe actual writes under the fixed training audit address and held-name proof."""
    parser, _, _, selector, reader = models.fitted[:5]
    wanted = {r['key']: r for r in risk_cases}
    rows = []
    for _, section, raw, frames in JOIN.old.partitions(paths, 'train', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        for frame in frames:
            d, t = key = frame.case.dialogue, frame.case.turn
            item = wanted.pop(key, None)
            if item is None:
                continue
            paid, actual, proof = item['field'], item['actual'], item['proof']
            public = parent.public_frame(frame)
            prefix = JOIN.visible_prefix(by_id[d], t)
            index = public.case.fields.index(paid)
            if frame.case.hidden[paid] != actual:
                raise ValueError('The recorded clean read differs from the native training read')
            context = PREV.COMBO.context(public, prefix, section, models)
            _, inherited = parent.prepare(public, prefix, section, (), context[-1]['frozen'], models)
            _, branches = PREV.read_scenarios(frame, public, prefix, section, (), index, context, models)
            matches = [(event, plans) for event, plans in branches if actual in RUN.response_values(event)]
            if len(matches) != 1:
                raise ValueError('The clean read must appear in exactly one branch')
            event, plans = matches[0]
            base = inherited.apply(event, actual, plans['candidate'])
            older = guard.confirmation.Edits({paid: proof}).apply(event, actual, base)
            revised = guard.Edits({paid: proof}).apply(event, actual, base)
            if older.world.plan != base.world.plan or revised.world.plan != base.world.plan:
                raise ValueError('Compatible-name veto changed a closed plan')
            states = [p.render(materialize(p.world, paid, actual)) for p in (base, older, revised)]
            exact = [all(value in labels for value, labels in zip(state, frame.case.reference, strict=True)) for state in states]
            rows.append({'key': key, 'field': paid, 'actual': actual, 'proposed': proof.name,
                         'prior_changed': states[1] != states[0], 'guarded_changed': states[2] != states[0],
                         'exact_grounded_prior_guarded': exact})
    if wanted:
        raise ValueError('Failed to rebuild held-name training risk cases')
    return {'prior_actual_writes': sum(r['prior_changed'] for r in rows),
            'guard_actual_writes': sum(r['guarded_changed'] for r in rows),
            'prior_five_slot_losses': sum(before and not prior for before, prior, _ in (r['exact_grounded_prior_guarded'] for r in rows)),
            'guarded_five_slot_losses': sum(before and not guarded for before, _, guarded in (r['exact_grounded_prior_guarded'] for r in rows)),
            'records': rows}


def points(row, method):
    return row['candidate'] if method == 'candidate' else row['controls'][method]


def rescore(prior, grounded, addresses):
    scores, vetoes = {}, {}
    for method in ARMS:
        old = points(prior, method)
        original = points(grounded, method)
        edits = prior['changes'].get(method, ())
        masses = [(e['new_exact']-e['prior_exact'])*e['mass'] for e in edits]
        np.testing.assert_allclose(original[0]+fsum(masses), old[0], atol=PREV.EPS, rtol=0.)
        np.testing.assert_allclose(original[1], old[1], atol=PREV.EPS, rtol=0.)
        role = addresses[method][0]
        vetoed = [e for e in edits if guard.protect(e['before'], e['after'], role)]
        if vetoed:
            vetoes[method] = vetoed
        delta = fsum((e['new_exact']-e['prior_exact'])*e['mass'] for e in vetoed)
        scores[method] = [old[0]-delta, old[1]]
    controls = dict(prior['controls'], parent=prior['candidate'], shared_ec2=scores['shared_ec2'], shared_mi=scores['shared_mi'])
    return {'key': prior['key'], 'read': prior['read'], 'endpoints': prior['endpoints'],
            'candidate': scores['candidate'], 'controls': controls, 'vetoed': vetoes,
            'prior_candidate_edited': bool(prior['changes'].get('candidate'))}


def branch_plans(arm):
    return {v: b['plan'] for b in arm['branches'] for v in b['responses']}


def verify(paths, models, candidate, results):
    """Rebuild native predictions on vetoes and unvetoed noise repairs."""
    parser, _, _, selector, reader = models.fitted[:5]
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    old = guard.confirmation.Candidate.load(candidate.parent, models.route[0].venue_names)
    checked = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        records = results[section]['records']
        wanted = {tuple(row['key']): row for row in records if row['vetoed']}
        repairs = [row for row in records if row['prior_candidate_edited'] and not row['vetoed']]
        wanted.update((tuple(row['key']), row) for row in repairs[:2])
        if not wanted:
            checked[section] = 0
            continue
        if section == 'metadata':
            dense, _, _ = RUN.trippy.encode(raw, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
        else:
            texts, digest = RUN.trippy.text_bundle(raw)
            dense, _ = RUN.trippy.cached(paths.features/'embeddings', 'val', texts, digest, parser['weight_sha'])
        embeddings = {(d, t): v for (d, t, _, _), v in zip(RUN.raw_text(raw), dense, strict=True)}
        checked[section] = len(wanted)
        for frame in frames:
            d, t = frame.case.dialogue, frame.case.turn
            row = wanted.pop((d, t), None)
            if row is None:
                continue
            native = d.split(':', 1)[1]
            prefix = JOIN.visible_prefix(by_id[d], t)
            messages = release[native]['messages'][:t] if section == 'metadata' else ()
            args = frame, frame, prefix, embeddings[d, t], section, messages, models
            before = RUN.predict(*args, candidate=old)
            after = RUN.predict(*args, candidate=candidate)
            for method, trace in before['arms'].items():
                updated = after['arms'][method]
                if method not in PREV.NATIVE_ARMS and trace != updated:
                    raise ValueError(f'An independent comparator changed at {d}/{t}/{method}')
                if updated['reads'] != trace['reads'] or branch_plans(updated) != branch_plans(trace):
                    raise ValueError(f'The read or closed plan changed at {d}/{t}/{method}')
            paid, = after['arms']['candidate']['reads']
            poisoned = PREV.public_mutation(frame, paid)
            masked = RUN.predict(poisoned, poisoned, *args[2:], candidate=candidate)
            if masked['arms']['candidate'] != after['arms']['candidate']:
                raise ValueError('Unpaid values or gold reached the compatibility guard')
            truth = PREV.scoring.english_frames(release, {native: {t}})[native, None, t]
            observed = replay.grounded.native_scores(after, section, frame, truth)
            for m, native_arm in zip(ARMS, PREV.NATIVE_ARMS, strict=True):
                np.testing.assert_allclose(observed[native_arm], points(row, m), atol=PREV.EPS, rtol=0.)
        if wanted:
            raise ValueError('Incomplete native verification')
    return checked


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new output directory')
    models, parent, grounded = replay.load_parent(paths)
    prior, lock = (RUN.intake.read(BASE/f'{f}.json') for f in ('development', 'freeze'))
    if (prior['freeze'] != sha(BASE/'freeze.json') or prior['parent'] != sha(replay.BASE/'development.json')
            or lock['implementation'] != sha(guard.confirmation.__file__) or lock['driver'] != sha(replay.__file__)):
        raise ValueError('Use the frozen paid venue evidence')
    audit, cases = audit_names(paths, models.route[0].venue_names)
    print('Held-name training', audit['counts'], flush=True)
    audit['closed_replay'] = audit_closed_reads(paths, models, parent, cases)
    print('Closed training', {k: v for k, v in audit['closed_replay'].items() if k != 'records'}, flush=True)
    paths.output.mkdir()
    sealed = paths.output/'freeze.json'
    atomic_json(sealed, {'stage': 'paid_venue_compatible_read_veto', 'implementation': sha(guard.__file__),
                         'driver': sha(__file__), 'parent': sha(BASE/'freeze.json'), 'training_roster': sha(paths.reference),
                         'training': audit, 'read_budget': 1, 'noise': .25})
    family = prior['family'] + 2*len(prior['groups'])*len(PREV.CONTROLS)
    selections = RUN.intake.read(PREV.SELECTIONS)['groups']
    groups = {}
    for section, cohort in prior['groups'].items():
        by_id = {tuple(r['key']): r for r in grounded['groups'][section]['records']}
        fixed = {tuple(r['key']): r for r in selections[section]['records']}
        rows = []
        for row in cohort['records']:
            key = tuple(row['key'])
            read = fixed.pop(key)
            addresses = {m: read['legal'][read['choices'][r]] for m, r in READERS.items()}
            if row['read'] != addresses['candidate']:
                raise ValueError('Original guarded choice or read interface changed')
            rows.append(rescore(row, by_id.pop(key), addresses))
        if by_id or fixed:
            raise ValueError('Incomplete original development roster')
        summary = PREV.summarize(rows, family)
        summary['veto_frames'] = {m: sum(m in r['vetoed'] for r in rows) for m in ARMS}
        groups[section] = {'summary': summary, 'records': rows}
        print(section, summary, flush=True)
    candidate = guard.Candidate.load(parent, models.route[0].venue_names)
    checked = verify(paths, models, candidate, groups)
    atomic_json(paths.output/'development.json', {'stage': 'paid_venue_compatible_read_development',
                                                  'freeze': sha(sealed), 'family': family, 'native_verified': checked,
                                                  'parent': sha(BASE/'development.json'), 'groups': groups})
    print('Native replay', checked, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    run(cli.parse_args())
