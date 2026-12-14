"""Audit explicit confirmations on training, then replay the original English development views."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_confirmed_single_offer as single
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import log_fields, release_values
from experiments.io import atomic_json, sha
from . import english_accepted_offer_replay as previous


RUN, JOIN, PREV = previous.RUN, previous.JOIN, previous.PREV
PAID_REPLAY = previous.previous
BASE = previous.BASE.parent/'accepted-offer'


def audit(paths, extractor):
    pinned = joblib.load(paths.reference)['rows']['train']
    if len(pinned) != 1834 or len({row['key'] for row in pinned}) != len(pinned):
        raise ValueError('Expected the original frozen training roster')
    raw, acts, _ = read_split(paths.data, 'train')
    dialogues = {d['dialogue_id']: d for d in raw}
    records = []
    for row in pinned:
        key = d, t = row['key']
        dialogue = dialogues[d]
        prefix = JOIN.visible_prefix(dialogue, t)
        targets = release_values(dialogue['turns'][t])
        for address, proof in single.confirmations(prefix, row['fields'], extractor).items():
            role, stamp = address
            factual = dict(log_fields(dialogue['turns'][stamp], acts[d][str(stamp)]))[role]
            records.append({'key': key, 'address': address, 'public_name': proof.name, 'address_value': factual,
                            'terminal_match': proof.name in targets[role]})
    return {'frames': len(pinned), 'address_matches': sum(r['public_name'] == r['address_value'] for r in records),
            'terminal_matches': sum(r['terminal_match'] for r in records), 'records': records}


def verify(paths, models, parent, proposed, section, release, raw, frames, rows):
    changed = {tuple(row['key']): row for row in rows if row['changes']}
    if not changed:
        return 0
    checked = len(changed)
    parser = models.fitted[0]
    if section == 'metadata':
        dense, _, _ = RUN.trippy.encode(raw, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
    else:
        texts, digest = RUN.trippy.text_bundle(raw)
        dense, _ = RUN.trippy.cached(paths.features/'embeddings', 'val', texts, digest, parser['weight_sha'])
    embeddings = {(d, t): v for (d, t, _, _), v in zip(RUN.raw_text(raw), dense, strict=True)}
    by_id = {d['dialogue_id']: d for d in raw}
    for frame in frames:
        key = d, t = frame.case.dialogue, frame.case.turn
        row = changed.pop(key, None)
        if row is None:
            continue
        native = d.split(':', 1)[1]
        prefix = JOIN.visible_prefix(by_id[d], t)
        messages = release[native]['messages'][:t] if section == 'metadata' else ()
        args = frame, frame, prefix, embeddings[key], section, messages, models
        old = RUN.predict(*args, candidate=parent)['arms']
        new = RUN.predict(*args, candidate=proposed)
        for method, trace in old.items():
            other = new['arms'][method]
            if method not in PREV.NATIVE_ARMS and trace != other:
                raise ValueError('An independent comparator changed under the confirmation rule')
            if trace['reads'] != other['reads'] or PAID_REPLAY.branch_plans(trace) != PAID_REPLAY.branch_plans(other):
                raise ValueError('The confirmation rule changed a read address or a COPY plan')
        paid, = new['arms']['candidate']['reads']
        masked = PREV.public_mutation(frame, paid)
        if RUN.predict(masked, masked, *args[2:], candidate=proposed)['arms']['candidate'] != new['arms']['candidate']:
            raise ValueError('The confirmation rule used a hidden value or label')
        truth = PREV.scoring.english_frames(release, {native: {t}})[native, None, t]
        scores = PAID_REPLAY.replay.grounded.native_scores(new, section, frame, truth)
        for m, native_arm in zip(previous.ARMS, PREV.NATIVE_ARMS, strict=True):
            np.testing.assert_allclose(scores[native_arm], PAID_REPLAY.points(row, m), rtol=0., atol=PREV.EPS)
    if changed:
        raise ValueError('The native replay skipped a changed frame')
    return checked


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new evaluation directory')
    models, guarded = previous.guarded.load_models(paths)
    parent = previous.accepted.Candidate(guarded)
    proposed = single.Candidate(parent)
    known = RUN.intake.read(BASE/'development.json')
    seal = BASE/'freeze.json'
    old_lock = RUN.intake.read(seal)
    if (known['stage'] != 'accepted_offer_development' or known['freeze'] != sha(seal)
            or old_lock['source'] != sha(previous.accepted.__file__) or old_lock['driver'] != sha(previous.__file__)):
        raise ValueError('Expected the frozen accepted-offer decoder')
    training = audit(paths, models.route[0])
    print('Training', {k: v for k, v in training.items() if k != 'records'}, len(training['records']), flush=True)
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'stage': 'single_offer_training_audit', 'source': sha(single.__file__), 'driver': sha(__file__),
                       'parent': sha(seal), 'training': training, 'training_roster': sha(paths.reference),
                       'training_release': sha(paths.data/'train.json.zip'), 'read_budget': 1, 'noise': .25})
    if not training['records'] or training['address_matches'] != len(training['records']):
        raise ValueError('The single-offer witness did not fully agree with the observed training field')
    family = known['family'] + 2*len(known['groups'])*len(PREV.CONTROLS)
    selections = RUN.intake.read(PREV.SELECTIONS)['groups']
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    parser, _, _, selector, reader = models.fitted[:5]
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        observed = {tuple(r['key']): r for r in known['groups'][section]['records']}
        fixed = {tuple(r['key']): r for r in selections[section]['records']}
        rows = []
        for frame in frames:
            case = frame.case
            key = d, t = case.dialogue, case.turn
            before, selection = observed.pop(key), fixed.pop(key)
            prefix = JOIN.visible_prefix(by_id[d], t)
            addresses = {m: selection['choices'][name] for m, name in PAID_REPLAY.READERS.items()}
            if list(case.fields[addresses['candidate']]) != before['read'] or [list(q) for q in case.fields] != selection['legal']:
                raise ValueError('The frozen historical read or legal menu changed')
            proofs = single.confirmations(prefix, case.fields, models.route[0])
            addressed = sorted({i for i in addresses.values() if case.fields[i] in proofs})
            replay = {}
            if addressed:
                public = parent.public_frame(frame)
                context = PREV.COMBO.context(public, prefix, section, models)
                messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                chosen, inherited = parent.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
                if chosen != addresses['candidate']:
                    raise ValueError('The replay changed the pre-read decision')
                for i in addressed:
                    replay[i] = previous.replay(frame, public, prefix, section, messages, i, context, models,
                                                inherited, single.guarded.Edits(proofs))
            scores = {m: PAID_REPLAY.points(before, m) for m in previous.ARMS}
            changes = {}
            for m, i in addresses.items():
                if i in replay:
                    trace = replay[i]
                    np.testing.assert_allclose(scores[m], trace['before'], atol=PREV.EPS, rtol=0.)
                    scores[m] = trace['after']
                    if trace['edits']:
                        changes[m] = trace['edits']
            controls = dict(before['controls'], parent=before['candidate'], shared_ec2=scores['shared_ec2'], shared_mi=scores['shared_mi'])
            rows.append({'key': key, 'read': before['read'], 'endpoints': before['endpoints'], 'candidate': scores['candidate'],
                         'controls': controls, 'changes': changes})
        if observed or fixed:
            raise ValueError('The original development roster changed')
        summary = PREV.summarize(rows, family)
        summary['native_verified'] = verify(paths, models, parent, proposed, section, release, raw, frames, rows)
        groups[section] = {'summary': summary, 'records': rows}
        print(section, summary, flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'single_offer_development', 'family': family,
                                                  'freeze': sha(lock), 'parent': sha(BASE/'development.json'), 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    run(cli.parse_args())
