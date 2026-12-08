"""Audit paid venue confirmation on the pinned English training and development frames."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_paid_venue_confirmation as confirmation
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import log_fields, release_values
from benchmarks.edit_closure_open_replan import materialize, opening
from benchmarks.results.edit_closure_blind_intake_20261126 import english_grounded_venue_replay as grounded
from experiments.io import atomic_json, sha


RUN, JOIN, HERE, PREV = grounded.RUN, grounded.JOIN, grounded.HERE, grounded.previous
BASE = HERE/'grounded-venue'


def load_parent(paths):
    models, earlier, _ = grounded.parent_models(paths)
    freeze = RUN.intake.read(BASE/'freeze.json')
    baseline = RUN.intake.read(BASE/'development.json')
    if (freeze['implementation'] != sha(grounded.names.__file__) or freeze['driver'] != sha(grounded.__file__)
            or freeze['parent'] != sha(grounded.BASE/'freeze.json') or baseline['freeze'] != sha(BASE/'freeze.json')
            or freeze['training_archive'] != sha(paths.data/'train.json.zip') or freeze['training_roster'] != sha(paths.reference)):
        raise ValueError('Use the pinned grounded venue decoder')
    locators = {(r['role'], tuple(r['locator'])): next(iter(r['names'])) for r in freeze['training']['learned_locators']
                if len(r['names']) == 1}
    evidence = grounded.names.Grounding.build(models.route[0].venue_names, locators)
    return models, grounded.names.GroundedCandidate(earlier, evidence), baseline


def audit_training(paths, catalog):
    raw, acts, _ = read_split(paths.data, 'train')
    dialogues = {d['dialogue_id']: d for d in raw}
    frames = joblib.load(paths.reference)['rows']['train']
    if len(frames) != 1834 or len({r['key'] for r in frames}) != len(frames):
        raise ValueError('Expected the pinned training frame set')
    groups = {'all_addresses': Counter(), 'original_selector': Counter()}
    for row in frames:
        d, t = row['key']
        dialog = dialogues[d]
        ref = release_values(dialog['turns'][t])
        prefix = JOIN.visible_prefix(dialog, t)
        for (role, stamp), proof in confirmation.public_confirmations(prefix, row['fields'], catalog).items():
            actual = dict(log_fields(dialog['turns'][stamp], acts[d][str(stamp)]))[role]
            record = Counter({'confirmed': 1, 'factual_name_agreement': proof.name == actual,
                              'target_in_terminal_labels': proof.name in ref[role],
                              'would_override_factual_read': proof.intervenes(actual)})
            groups['all_addresses'].update(record)
            if row['fields'][row['controls']['frozen']] == (role, stamp):
                groups['original_selector'].update(record)
    return {'frames': len(frames), **{k: dict(v) for k, v in groups.items()}}


def replay(frame, public, prefix, section, messages, i, context, models, edits, proof):
    case = frame.case
    paid = case.fields[i]
    actual = case.hidden[paid]
    alphabet = set(case.priors[paid][0])
    _, branches = PREV.read_scenarios(frame, public, prefix, section, messages, i, context, models)
    new = confirmation.Edits({paid: proof})
    seen, changes, points = set(), Counter(), np.zeros(3)
    for event, plans in branches:
        for value in RUN.response_values(event):
            if value in seen:
                raise ValueError('Repeated read response')
            seen.add(value)
            before = edits.apply(event, value, plans['candidate'])
            after = new.apply(event, value, before)
            older, revised = (plan.render(materialize(plan.world, paid, value)) for plan in (before, after))
            changed = [k for k, (a, b) in enumerate(zip(older, revised, strict=True)) if a != b]
            if before.world.plan != after.world.plan or any(k != paid[0] for k in changed) or opening(after.world) not in (None, paid):
                raise ValueError('The intervention changed a binding, unrelated display or read budget')
            scores = tuple(int(all(v in ref for v, ref in zip(out, case.reference, strict=True))) for out in (older, revised))
            copy = sum(s >= 0 and JOIN.signature(atom) == s for s, atom in zip(case.sources, after.world.plan[3:], strict=True))
            mass = .75*(value == actual) + .25*(value in alphabet)/len(alphabet)
            points += mass*np.asarray((*scores, copy))
            if changed:
                changes[(older[paid[0]], revised[paid[0]], *scores, value == actual)] += mass
    if seen != alphabet | {actual}:
        raise ValueError('The replay omitted an IID25 response')
    return {'read': paid, 'before': points[[0, 2]].tolist(), 'after': points[[1, 2]].tolist(),
            'edits': [{'before': a, 'after': b, 'prior_exact': p, 'new_exact': q, 'factual': c, 'mass': mass}
                      for (a, b, p, q, c), mass in sorted(changes.items())]}


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new output directory')
    models, parent, baseline = load_parent(paths)
    candidate = confirmation.Candidate.load(parent, models.route[0].venue_names)
    audit = audit_training(paths, candidate.catalog)
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'stage': 'paid_venue_confirmation_train_audit', 'implementation': sha(confirmation.__file__),
                       'driver': sha(__file__), 'parent': sha(BASE/'freeze.json'), 'training': audit,
                       'read_budget': 1, 'noise': .25})
    print('Training', audit, flush=True)
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    selections = RUN.intake.read(PREV.SELECTIONS)['groups']
    parser, _, _, selector, reader = models.fitted[:5]
    family = baseline['family'] + 2*len(baseline['groups'])*len(PREV.CONTROLS)
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        known = {tuple(r['key']): r for r in baseline['groups'][section]['records']}
        choices = {tuple(r['key']): r for r in selections[section]['records']}
        rows = []
        for frame in frames:
            case = frame.case
            d, t = case.dialogue, case.turn
            key = d, t
            old, fixed = known.pop(key), choices.pop(key)
            prefix = JOIN.visible_prefix(by_id[d], t)
            addresses = {m: fixed['choices'][n] for m, n in zip(('candidate', 'shared_ec2', 'shared_mi'),
                                                                 ('guarded_copy', 'ec2', 'mi'), strict=True)}
            if [list(q) for q in case.fields] != fixed['legal'] or list(case.fields[addresses['candidate']]) != old['read']:
                raise ValueError(f'The frozen read menu changed at {key}')
            proof = confirmation.public_confirmations(prefix, tuple(case.fields[i] for i in addresses.values()), candidate.catalog)
            traces = {}
            if proof:
                public = candidate.public_frame(frame)
                context = PREV.COMBO.context(public, prefix, section, models)
                messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                chosen, edits = parent.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
                if chosen != addresses['candidate']:
                    raise ValueError(f'The parent selected a different address at {key}')
                by_address = {i: replay(frame, public, prefix, section, messages, i, context, models, edits, proof[case.fields[i]])
                              for i in sorted(set(addresses.values())) if case.fields[i] in proof}
                traces = {method: by_address[i] for method, i in addresses.items() if i in by_address}
            scores = {'candidate': old['candidate'], **{m: old['controls'][m] for m in ('shared_ec2', 'shared_mi')}}
            for m, result in traces.items():
                np.testing.assert_allclose(scores[m], result['before'], atol=PREV.EPS, rtol=0., err_msg=f'{key}/{m}')
                scores[m] = result['after']
            controls = dict(old['controls'], parent=old['candidate'], shared_ec2=scores['shared_ec2'], shared_mi=scores['shared_mi'])
            rows.append({'key': key, 'read': old['read'], 'endpoints': old['endpoints'], 'candidate': scores['candidate'],
                         'controls': controls, 'replayed': list(traces), 'changes': {m: r['edits'] for m, r in traces.items() if r['edits']}})
            if len(rows) % 50 == 0:
                print(section, len(rows), '/', len(frames), flush=True)
        if known or choices:
            raise ValueError('The original development roster changed')
        summary = PREV.summarize(rows, family)
        groups[section] = {'summary': summary, 'records': rows}
        print(section, summary, flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'paid_venue_confirmation_development', 'freeze': sha(lock),
                                                  'parent': sha(BASE/'development.json'), 'family': family, 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    run(cli.parse_args())
