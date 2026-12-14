"""Fit and replay endpoint display aliases using the pinned training and development rosters."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_endpoint_alias as aliases
from benchmarks import edit_closure_english_updates as parent
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_fresh_dialogue_scores as scoring
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_relative_slot_replay as previous
from benchmarks.replays.edit_closure_blind_intake_20261126.verify_english_updates import public_mutation
from benchmarks.replays.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import atomic_json, sha


JOIN, RUN, COMBO = previous.JOIN, previous.RUN, previous.COMBO
HERE = artifact_path(__file__).parent
BASELINE = HERE/'relative-slot'/'development.json'
SELECTIONS = HERE/'english-pair-copy-recovery.json'
CONTROLS = ('parent', 'shared_ec2', 'shared_mi', 'independent', 'fixed_plan', 'trippy_mpnet')
EPS = 1e-12
NATIVE_ARMS = {'candidate': 'guarded_copy', 'shared_decoder_ec2': 'ec2', 'shared_decoder_mi': 'mi'}


def training(paths, models):
    parser, _, _, frozen, reader = models.fitted[:5]
    pinned = [row['key'] for row in joblib.load(paths.reference)['rows']['train']]
    for _, _, raw, frames in JOIN.old.partitions(paths, 'train', parser, frozen, reader['vectorizer']):
        by_id = {row['dialogue_id']: row for row in raw}
        keys = [(frame.case.dialogue, frame.case.turn) for frame in frames]
        if len(keys) != len(set(keys)) or len(keys) != 1834 or set(keys) != set(pinned):
            raise ValueError('The original English training roster changed')
        return aliases.fit((d, JOIN.visible_prefix(by_id[d], t), frame.case.reference)
                           for (d, t), frame in zip(keys, frames, strict=True))
    raise ValueError('The pinned training partition is missing')


def read_scenarios(frame, public, prefix, section, messages, index, context, models):
    case = frame.case
    paid = public.case.fields[index]
    if paid[1] >= case.turn:
        raise ValueError('The English endpoint intervention requires a causal read')
    actual = case.hidden[paid]
    decoder, spans, hints, typed, matrix, _ = context
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    observed = parent.Candidate.observed_frame(public, paid, actual)
    update = JOIN.OpenUpdate(JOIN.StateCorrection(observed, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    example = JOIN.record(observed, update, opened, guard, paid, matrix[index], typed, spans, section)
    view = RUN.RAW.bundle(example, public.case.sources, prefix, {'fields': public.case.fields,
                          'controls': {'frozen': index}}, models.route)
    return example.scenarios, RUN.route_worlds(view, (case.dialogue, case.turn), paid, messages, models)


def replay_address(frame, public, prefix, section, messages, index, context, models, edits, proposal):
    case = frame.case
    paid = public.case.fields[index]
    actual = case.hidden[paid]
    alphabet = set(case.priors[paid][0])
    _, branches = read_scenarios(frame, public, prefix, section, messages, index, context, models)
    results, clean, changes = {}, None, Counter()
    for event, plans in branches:
        for response in RUN.response_values(event):
            if response in results:
                raise ValueError('The frozen response appears in multiple branches')
            base = edits.apply(event, response, plans['candidate'])
            revised = proposal.apply(event, response, base)
            if base.world is not revised.world or previous.fill.opening(revised.world) not in (None, paid):
                raise ValueError('Endpoint rendering changed the closed world or the read budget')
            observed = replace(event, response=response)
            old_values, values = (previous.fill.observe(p, observed) for p in (base, revised))
            if old_values[:3] != values[:3]:
                raise ValueError('Endpoint rendering changed a venue')
            scores = tuple(int(all(value in ref for value, ref in zip(answer, case.reference, strict=True)))
                           for answer in (old_values, values))
            copy = sum(target >= 0 and target == JOIN.signature(atom)
                       for target, atom in zip(case.sources, base.world.plan[3:], strict=True))
            results[response] = (*scores, copy)
            if response == actual:
                clean = {'base': old_values, 'revised': values, 'plan': revised.world.plan,
                         'reference': [sorted(ref) for ref in case.reference], 'sources': case.sources}
            if old_values != values:
                mass = .75 * (response == actual) + .25 * (response in alphabet) / len(alphabet)
                changes[(old_values, values, *scores)] += mass
    if results.keys() != alphabet | {actual} or clean is None:
        raise ValueError('The one-read response law failed to enumerate every IID25 branch')
    score = .75*np.asarray(results[actual]) + .25*np.mean([results[value] for value in sorted(alphabet)], axis=0)
    return {'read': paid, 'base': score[[0, 2]].tolist(), 'revised': score[[1, 2]].tolist(), 'clean': clean,
            'changes': [{'before': a, 'after': b, 'base_exact': x, 'revised_exact': y, 'mass': weight}
                        for (a, b, x, y), weight in sorted(changes.items())]}


def summarize(rows, family):
    scores = np.array([r['candidate'] for r in rows])
    delta = scores[:, None, :] - np.array([[r['controls'][m] for m in CONTROLS] for r in rows])
    delta[np.abs(delta) < EPS] = 0.
    bounds = intervals(rows, delta, family).transpose(1, 2, 0)
    return {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}),
            'accuracy_pct': (100*scores.sum(axis=0)/[len(rows), sum(r['endpoints'] for r in rows)]).tolist(),
            'compared_with': dict(zip(CONTROLS, bounds.tolist(), strict=True)),
            'fixed_frames': int((delta[:, 0, 0] > 0).sum()), 'regressed_frames': int((delta[:, 0, 0] < 0).sum())}


def native_check(frame, prefix, embedding, section, messages, models, base, candidate, original, result):
    before = RUN.predict(frame, frame, prefix, embedding, section, messages, models, candidate=base)
    after = RUN.predict(frame, frame, prefix, embedding, section, messages, models, candidate=candidate)
    for name, arm in before['arms'].items():
        update = after['arms'][name]
        if name in NATIVE_ARMS:
            prior = {v: (b['plan'], b['state'][:3]) for b in arm['branches'] for v in b['responses']}
            revised = {v: (b['plan'], b['state'][:3]) for b in update['branches'] for v in b['responses']}
            if update['reads'] != arm['reads'] or prior != revised:
                raise ValueError('Native alias rendering changed venues, bindings or a read address')
        elif update != arm:
            raise ValueError(f'Native alias rendering changed the independent comparator {name}')
    paid, = after['arms']['candidate']['reads']
    poisoned = public_mutation(frame, paid)
    masked = RUN.predict(poisoned, poisoned, prefix, embedding, section, messages, models, candidate=candidate)
    if masked['arms']['candidate'] != after['arms']['candidate']:
        raise ValueError('Hidden truth affected the native alias candidate')
    case = frame.case
    n = case.dialogue.split(':', 1)[1]
    key = n, None, case.turn
    truth = scoring.english_frames(original, {n: {case.turn}})[key]
    roster = [{'native_id': n, 'origin': ['development', n], 'frames': [
        {'turn': case.turn, 'addresses': [list(q) for q in case.fields], 'copy_labels': sum(k >= 0 for k in truth.sources)}]}]
    rule = gate.pinned_protocol('venue_relative')['rules']['metadata_taxi' if section == 'metadata' else 'crosswoz_test']
    _, values = gate.pair_rows(section, roster, [json.loads(json.dumps(after))], rule, {key: truth}, scoring.english_vocabulary())
    methods = ['candidate', *rule['controls']]
    for method, arm in NATIVE_ARMS.items():
        np.testing.assert_allclose(values[0, methods.index(method)], result[arm]['revised'], atol=EPS, rtol=0.)


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new output directory')
    models = RUN.load_models(paths, 'venue_relative')
    catalog, evidence = training(paths, models)
    frozen = [{'slot': slot, 'surface': name, 'qualifier': qualifier, 'rendered': label}
              for (slot, name, qualifier), label in sorted(catalog.items())]
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'stage': 'endpoint_alias_train_only', 'source': sha(aliases.__file__), 'driver': sha(__file__),
                       'training_roster': sha(paths.reference), 'training_archive': sha(paths.data/'train.json.zip'),
                       'parent': RUN.identities('venue_relative'), 'read_budget': 1, 'noise': .25,
                       'catalog': frozen, 'evidence': evidence})
    print('Training-only licensed endpoint renderings:', frozen, flush=True)
    if paths.fit_only:
        return
    parser, _, _, selector, reader = models.fitted[:5]
    baseline = RUN.intake.read(BASELINE)
    selections = RUN.intake.read(SELECTIONS)['groups']
    development = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    candidate = parent.Candidate.load(models)
    native_candidate = aliases.EndpointCandidate(candidate, catalog)
    family = baseline['family'] + 2*len(baseline['groups'])*len(CONTROLS)
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {row['dialogue_id']: row for row in raw}
        prior = {tuple(r['key']): r for r in baseline['groups'][section]['records']}
        mandated = {tuple(r['key']): r for r in selections[section]['records']}
        rows = []
        embeddings = None
        for frame in frames:
            case = frame.case
            key = case.dialogue, case.turn
            old, fixed = prior.pop(key), mandated.pop(key)
            prefix = JOIN.visible_prefix(by_id[case.dialogue], case.turn)
            messages = development[case.dialogue.split(':', 1)[1]]['messages'][:case.turn] if section == 'metadata' else ()
            proposal = aliases.EndpointAliases.prepare(prefix, catalog)
            scores = old['variants']['exact_witness']
            parent_scores = {'guarded_copy': scores['candidate'], 'ec2': scores['controls']['ec2_shared'],
                             'mi': scores['controls']['mi_shared']}
            evidence = {}
            # If no licensed route appears, the intervention is an identity for
            # every possible response and shares all previous measured arms.
            if proposal.changes:
                public = candidate.public_frame(frame)
                context = COMBO.context(public, prefix, section, models)
                chosen, edits = candidate.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
                if chosen != fixed['choices']['guarded_copy'] or [list(q) for q in case.fields] != fixed['legal']:
                    raise ValueError(f'The original selector changed at {key}')
                ids = {name: fixed['choices'][name] for name in parent_scores}
                replays = {i: replay_address(frame, public, prefix, section, messages, i, context, models, edits, proposal)
                           for i in sorted(set(ids.values()))}
                evidence = {name: replays[i] for name, i in ids.items()}
                for name, result in evidence.items():
                    np.testing.assert_allclose(result['base'], parent_scores[name], atol=EPS, rtol=0., err_msg=f'{key}/{name}')
                if embeddings is None:
                    if section == 'metadata':
                        dense, _, _ = RUN.trippy.encode(raw, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
                    else:
                        texts, digest = RUN.trippy.text_bundle(raw)
                        dense, _ = RUN.trippy.cached(paths.features/'embeddings', 'val', texts, digest, parser['weight_sha'])
                    embeddings = {(d, t): value for (d, t, _, _), value in zip(RUN.raw_text(raw), dense, strict=True)}
                native_check(frame, prefix, embeddings[key], section, messages, models, candidate, native_candidate,
                             development, evidence)
            scores_after = {name: evidence[name]['revised'] if name in evidence else score
                            for name, score in parent_scores.items()}
            controls = {'parent': parent_scores['guarded_copy'], 'shared_ec2': scores_after['ec2'],
                        'shared_mi': scores_after['mi'], **{m: scores['controls'][m] for m in CONTROLS[3:]}}
            rows.append({'key': key, 'endpoints': old['endpoints'], 'read': old['read'], 'candidate': scores_after['guarded_copy'],
                         'controls': controls, 'evidence': evidence})
        if prior or mandated:
            raise ValueError('The original English development roster changed')
        summary = summarize(rows, family)
        summary['native_verified_frames'] = sum(bool(row['evidence']) for row in rows)
        print(section, summary, flush=True)
        groups[section] = {'summary': summary, 'records': rows}
    atomic_json(paths.output/'development.json', {'stage': 'eng_endpoint_alias_development', 'family': family,
                                                  'freeze': sha(lock), 'baseline': sha(BASELINE), 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    cli.add_argument('--fit-only', action='store_true')
    run(cli.parse_args())
