"""Replay evidence-backed venue renderings on the original English train/dev roster."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_grounded_venue_names as names
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import release_values
from benchmarks.results.edit_closure_blind_intake_20261126 import english_endpoint_alias_replay as previous
from experiments.io import atomic_json, sha


RUN, JOIN, HERE = previous.RUN, previous.JOIN, previous.HERE
BASE = HERE/'endpoint-alias'
FIELDS, EPS = previous.NATIVE_ARMS, previous.EPS


def parent_models(paths):
    models = RUN.load_models(paths, 'venue_relative')
    freeze, scores = map(RUN.intake.read, (BASE/'freeze.json', BASE/'development.json'))
    if (freeze['stage'] != 'endpoint_alias_train_only' or freeze['source'] != sha(previous.aliases.__file__)
            or freeze['driver'] != sha(previous.__file__) or freeze['parent'] != RUN.identities('venue_relative')
            or freeze['training_roster'] != sha(paths.reference) or scores['freeze'] != sha(BASE/'freeze.json')):
        raise ValueError('Use the verified English endpoint alias parent and the pinned training roster')
    catalog = {(r['slot'], r['surface'], r['qualifier']): r['rendered'] for r in freeze['catalog']}
    base = previous.aliases.EndpointCandidate(previous.parent.Candidate.load(models), catalog)
    return models, base, scores


def training(paths, vocab):
    records = joblib.load(paths.reference)['rows']['train']
    dialogues = {d['dialogue_id']: d for d in read_split(paths.data, 'train')[0]}
    limits = defaultdict(int)
    for row in records:
        key, turn = row['key']
        limits[key] = max(turn, limits[key])
    if len(records) != 1834 or len({r['key'] for r in records}) != len(records):
        raise ValueError('Expected exactly the frozen English training frames')
    locators, learned = names.train_locators(((d, JOIN.visible_prefix(dialogues[d], t)) for d, t in limits.items()), vocab)
    grounded = names.Grounding.build(vocab, locators)
    support = Counter()
    for row in records:
        dialogue, turn = row['key']
        raw = dialogues[dialogue]
        prefix = JOIN.visible_prefix(raw, turn)
        truth = release_values(raw['turns'][turn])
        proof = grounded.prepare(prefix, row['fields'])
        for (role, _), titles in proof.titles.items():
            _, candidate = titles[0]
            support['title_witnesses'] += 1
            support['title_witness_in_training_labels'] += candidate in truth[role]
        for (role, _), candidate in proof.locators.items():
            support['locator_route_witnesses'] += 1
            support['locator_route_witness_in_training_labels'] += candidate in truth[role]
    return grounded, {'frames': len(records), 'dialogues': len(limits), 'learned_locators': learned,
                      'title_index_sizes': [len(i) for i in grounded.title_index], 'training_support': dict(support)}


def native_scores(packet, section, frame, truth):
    rule = previous.gate.pinned_protocol('venue_relative')['rules']['metadata_taxi' if section == 'metadata' else 'crosswoz_test']
    client, service, turn = packet['key']
    roster = [{'native_id': client, 'origin': ['development', client], 'frames': [
        {'turn': turn, 'addresses': [list(q) for q in frame.case.fields], 'copy_labels': sum(s >= 0 for s in truth.sources)}]}]
    _, values = previous.gate.pair_rows(section, roster, [json.loads(json.dumps(packet))], rule,
                                        {(client, service, turn): truth}, previous.scoring.english_vocabulary())
    return dict(zip(['candidate', *rule['controls']], values[0], strict=True))


def changes(before, after, proof):
    if before['reads'] != after['reads']:
        raise ValueError('Venue rendering changed the paid historical address')
    paid, = after['reads']
    original = {x: (b['plan'], b['state']) for b in before['branches'] for x in b['responses']}
    transformed = {x: (b['plan'], b['state']) for b in after['branches'] for x in b['responses']}
    if original.keys() != transformed.keys():
        raise ValueError('Venue rendering changed the IID25 response space')
    trace = defaultdict(list)
    for response, (plan, old) in original.items():
        bound, new = transformed[response]
        if plan != bound:
            raise ValueError('Venue rendering changed a closed plan')
        if old == new:
            continue
        edited = tuple(i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b)
        agreement = proof.locators.get(paid)
        if any(i >= 3 and (plan[i] != paid or response != agreement or new[i] != agreement) for i in edited):
            raise ValueError('An endpoint was altered without its shared locator and exact response')
        reason = 'locator' if agreement is not None and response == agreement and any(
            plan[i] == paid and new[i] == agreement for i in edited) else 'title'
        trace[(reason, old, new)].append(response)
    return [{'cue': cue, 'before': old, 'after': new, 'responses': sorted(responses)}
            for (cue, old, new), responses in sorted(trace.items())]


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new output directory')
    models, base, baseline = parent_models(paths)
    extractor = models.route[0]
    grounded, support = training(paths, extractor.venue_names)
    candidate = names.GroundedCandidate(base, grounded)
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'stage': 'grounded_venue_training_freeze', 'implementation': sha(names.__file__), 'driver': sha(__file__),
                       'training_archive': sha(paths.data/'train.json.zip'), 'training_roster': sha(paths.reference),
                       'parent': sha(BASE/'freeze.json'), 'training': support, 'read_budget': 1, 'noise': .25})
    print({k: v for k, v in support.items() if k != 'learned_locators'},
          'licensed locators:', len(grounded.locator_index), flush=True)
    parser, _, _, selector, reader = models.fitted[:5]
    archive = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    groups = {}
    family = baseline['family'] + 2*len(baseline['groups'])*len(previous.CONTROLS)
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        known = {tuple(r['key']): r for r in baseline['groups'][section]['records']}
        if section == 'metadata':
            dense, _, _ = RUN.trippy.encode(raw, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
        else:
            texts, digest = RUN.trippy.text_bundle(raw)
            dense, _ = RUN.trippy.cached(paths.features/'embeddings', 'val', texts, digest, parser['weight_sha'])
        embeddings = {(d, t): v for (d, t, _, _), v in zip(RUN.raw_text(raw), dense, strict=True)}
        selected = defaultdict(set)
        for frame in frames:
            selected[frame.case.dialogue.split(':', 1)[1]].add(frame.case.turn)
        references = previous.scoring.english_frames(archive, selected)
        rows, checked = [], 0
        for frame in frames:
            d, t = frame.case.dialogue, frame.case.turn
            key = d, t
            old = known.pop(key)
            roster_name = d.split(':', 1)[1]
            prefix = JOIN.visible_prefix(by_id[d], t)
            proof = grounded.prepare(prefix, frame.case.fields)
            scores = {'candidate': old['candidate'], 'shared_decoder_ec2': old['controls']['shared_ec2'],
                      'shared_decoder_mi': old['controls']['shared_mi']}
            effects = {}
            if proof.titles or proof.locators:
                messages = archive[roster_name]['messages'][:t] if section == 'metadata' else ()
                args = frame, frame, prefix, embeddings[key], section, messages, models
                original = RUN.predict(*args, candidate=base)
                amended = RUN.predict(*args, candidate=candidate)
                for arm, trace in original['arms'].items():
                    if arm in FIELDS:
                        edits = changes(trace, amended['arms'][arm], proof)
                        if edits:
                            effects[arm] = edits
                    elif trace != amended['arms'][arm]:
                        raise ValueError(f'Unrelated comparator {arm} changed at {key}')
                if effects:
                    # Each actual edit must survive replacement of all hidden
                    # labels and unpaid payloads at the original read boundary.
                    paid, = amended['arms']['candidate']['reads']
                    poisoned = previous.public_mutation(frame, paid)
                    masked = RUN.predict(poisoned, poisoned, *args[2:], candidate=candidate)
                    if masked['arms']['candidate'] != amended['arms']['candidate']:
                        raise ValueError('Hidden truth reached the native venue rendering')
                labels = references[roster_name, None, t]
                truth_before = native_scores(original, section, frame, labels)
                truth_after = native_scores(amended, section, frame, labels)
                for arm in FIELDS:
                    np.testing.assert_allclose(truth_before[arm], scores[arm], atol=EPS, rtol=0., err_msg=f'{key}/{arm}')
                    np.testing.assert_allclose(truth_after[arm][1], scores[arm][1], atol=EPS, rtol=0.)
                    scores[arm] = truth_after[arm].tolist()
                checked += 1
                if checked % 20 == 0:
                    print(section, checked, 'native cases checked', flush=True)
            controls = dict(old['controls'], parent=old['candidate'], shared_ec2=scores['shared_decoder_ec2'],
                            shared_mi=scores['shared_decoder_mi'])
            rows.append({'key': key, 'read': old['read'], 'endpoints': old['endpoints'], 'candidate': scores['candidate'],
                         'controls': controls, 'changes': effects})
        if known:
            raise ValueError('The pinned English development roster changed')
        summary = previous.summarize(rows, family)
        summary['native_cases'] = checked
        summary['changed_candidate_frames'] = sum('candidate' in r['changes'] for r in rows)
        groups[section] = {'summary': summary, 'records': rows}
        print(section, summary, flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'grounded_venue_development', 'freeze': sha(lock), 'family': family,
                                                  'parent': sha(BASE/'development.json'), 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    run(cli.parse_args())
