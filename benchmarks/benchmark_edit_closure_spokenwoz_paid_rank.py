"""Train a shared paid-response ranker and evaluate new, unscored dialogues."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_reader as shared
from .benchmark_edit_closure_copy_rank import other_queries, replay_query
from .edit_closure_copy_rank import fit_reranker, frame_view
from .edit_closure_crosswoz import public_frames
from .edit_closure_open_replan import opening
from .edit_closure_spokenwoz import RELEASE_SHA, dialogue, encode, fingerprint, references
from .edit_closure_spokenwoz_dev import DEV_IDS, DEV_RELEASE, check_input, parse_inputs
from .edit_closure_replan import ReplanCase


ARMS = ('closed', 'ec2', 'independent', 'mi', 'same_read_independent', 'original_closed')
BLEND = .70


def reserve(paths, parent):
    for attr, digest in (('dev_release', DEV_RELEASE), ('dev_ids', DEV_IDS), ('test_release', RELEASE_SHA)):
        check_input(getattr(paths, attr), digest)
    prior = references(paths.data, paths.past, paths.sgd)
    blocked_ids = set.union(*(x[1] for x in prior.values()))
    blocked_hashes = set.union(*(x[2] for x in prior.values()))
    for entry in (*parent['cohorts']['fit'], *parent['cohorts']['fresh']):
        blocked_ids.add(entry['dialogue'].split(':', 1)[1].casefold())
        blocked_hashes.add(entry['transcript'])
    test = shared.read(paths.test_release)
    dev = paths.dev_ids.read_text().splitlines()
    blocked_ids.update(name.casefold() for name in (*test, *dev))
    archive = shared.read(paths.dev_release)
    blocked_hashes.update(fingerprint(t['text'] for t in r['log']) for r in (*test.values(), *(archive[k] for k in dev)))
    raw, acts, roster = [], {}, []
    for identity, entry in sorted(archive.items()):
        if identity.casefold() in blocked_ids:
            continue
        digest = fingerprint(t['text'] for t in entry['log'])
        if digest in blocked_hashes:
            continue
        blocked_hashes.add(digest)
        converted, actions = dialogue(identity, entry['log'])
        eligible = list(public_frames(converted, actions))
        if eligible:
            key = converted['dialogue_id']
            acts[key] = actions
            raw.append(converted)
            roster.append({'dialogue': key, 'transcript': digest, 'turns': eligible})
    return raw, acts, roster


def plan_features(world, activity, options):
    paid = opening(world)
    evidence = [np.log(world.proposal_mass), sum(q == paid for q in world.plan) if paid is not None else 0]
    for i, v in enumerate(world.plan):
        bound = paid is not None and v == paid
        evidence.extend((activity[i], float(v is not None), float(bound),
                         float(bound and paid[0] == i), options[i][v] if not bound else 0.))
    return evidence


def ranked(frame, extractor, model, parser):
    fields, worlds, priors, activity, options = shared.predict(frame, extractor, model, parser['routes']['vocab'])
    details = np.asarray([plan_features(world, activity, options) for world in worlds])
    case = ReplanCase(frame.key[0], frame.key[1], priors, fields, worlds, details, frame.turn.reference,
                      {q: frame.hidden[q] for q in fields}, (-1, -1))
    model = {'prior': shared.ProposalPrior(), 'trust': parser['trust'], 'guard': ('any', 0.)}
    return frame_view(case, frame.turn, model, shared.RATE)


def evaluate(frame, ranker, trust):
    queries = other_queries(frame)
    methods = {'closed': queries['analytic'], 'ec2': queries['ec2'], 'independent': queries['local_analytic'],
               'mi': queries['mi'], 'same_read_independent': queries['analytic']}
    scores, reads = {}, {}
    for m, q in methods.items():
        local = m in ('independent', 'same_read_independent')
        result = replay_query(frame, q, trust, ranker, BLEND, local=local)
        scores[m] = (result.exact, int(result.clean['correct']))
        reads[m] = result.clean
        if q not in frame.case.fields or result.clean['field'] != q or q[1] >= frame.case.turn:
            raise ValueError('A comparator failed the exact one-read check')
        if local and sum(a != b for a, b in zip(result.clean['answer'], frame.case.worlds[frame.start].answer, strict=True)) > 1:
            raise ValueError('A local comparator modified multiple output slots')
    original = shared.evaluation(frame.case, shared.ProposalPrior(), shared.RATE, trust, retain=True, open_mode=True)
    scores['original_closed'] = (original['expected']['replan'], int(original['clean']['replan']['correct']))
    reads['original_closed'] = original['clean']['replan']
    return {'key': (frame.case.dialogue, frame.case.turn), 'fields': frame.case.fields, 'scores': scores, 'reads': reads,
            'active': sum('' not in r for r in frame.case.reference)}


def run(paths):
    parent = shared.read(paths.split/'roster.json')
    fit = shared.read(paths.reader_run/'freeze.json')
    model_path = paths.reader_run/'spokenwoz-reader.joblib'
    if (fit['fit']['spokenwoz'] != sha(model_path) or fit['split'] != sha(paths.split/'roster.json')
            or fit['source'] != sha(shared.__file__) or fit['parser'] != sha(shared.PARSER)):
        raise ValueError('Expected the exact frozen reader, model and training roster')
    raw, acts, roster = reserve(paths, parent)
    if not roster:
        raise ValueError('There is no remaining independent development corpus')
    expected = {(r['dialogue'], t) for r in roster for t in r['turns']}
    paths.output.mkdir()
    roster_file = paths.output/'roster.json'
    atomic_json(roster_file, {'source': sha(__file__), 'parent': fit['split'], 'dialogues': roster})
    print('Locked reserve', len(roster), 'dialogues and', len(expected), 'frames', flush=True)
    parser = joblib.load(shared.PARSER)
    vector, digest, text_sha = encode(raw, paths.weights, paths.cache/'rank-reserve', parser['weight_sha'])
    model = joblib.load(model_path)
    routes = parser['routes']
    extractor = shared.VenueEvidence(routes['places'], routes['vocab'])
    train = [ranked(r, extractor, model, parser) for r in shared.corpus(paths.split, paths.cache, 'fit', parent, parser)]
    ranker, count = fit_reranker(train, parser['trust'], shared.RATE)
    file = paths.output/'ranker.joblib'
    joblib.dump(ranker, file)
    print('Ranker fit', len(train), 'frames,', count, 'ordered comparisons', flush=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'reader': sha(model_path), 'prior': sha(paths.reader_run/'freeze.json'),
                'training_frames': len(train), 'roster': sha(roster_file), 'ranker': sha(file), 'text_sha': text_sha,
                'read_budget': 1, 'rate': shared.RATE, 'methods': ARMS, 'blend': BLEND})
    records = []
    for frame in shared.frames(raw, acts, routes['vocab'], routes['places'], vector, shared.frame_index(roster)):
        records.append(evaluate(ranked(frame, extractor, model, parser), ranker, parser['trust']))
    if len(records) != len(expected) or {r['key'] for r in records} != expected:
        raise ValueError('Held-out scoring did not match the frozen roster')
    panels = {}
    for name, minimum in (('full', 0), ('active', 1), ('multi_active', 2)):
        rows = [r for r in records if r['active'] >= minimum]
        matrix = np.asarray([[r['scores'][m] for m in ARMS] for r in rows])
        contrast = (matrix[:, :1] - matrix[:, 1:]).reshape(len(rows), -1)
        contrast[np.abs(contrast) < 1e-12] = 0.
        counts, totals = shared.previous.independent_units([r['key'] for r in rows], contrast)
        if len(counts) < 2:
            raise ValueError('Not enough independent units for the comparison')
        panels[name] = {'frames': len(rows), 'dialogues': len(counts),
                        'percent': dict(zip(ARMS, (100*matrix.mean(axis=0)).tolist(), strict=True)),
                        'closed_minus_control_pp': dict(zip(ARMS[1:], shared.previous.intervals(counts, totals).tolist(), strict=True))}
        print(name, panels[name]['percent'], flush=True)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'panels': panels, 'records': records})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    parse_inputs(cli)
    cli.add_argument('--split', type=Path, required=True)
    cli.add_argument('--reader-run', type=Path, required=True)
    run(cli.parse_args())
