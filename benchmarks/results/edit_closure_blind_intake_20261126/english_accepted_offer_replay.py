"""Test closed read fallback on explicitly accepted venue offers in the original English splits."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_accepted_offer_read as accepted
from benchmarks import edit_closure_fresh_english_venue_guard as guarded
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import log_fields, release_values
from benchmarks.edit_closure_open_replan import materialize
from benchmarks.results.edit_closure_blind_intake_20261126 import english_paid_venue_guard_replay as previous
from experiments.io import atomic_json, sha


RUN, JOIN, PREV = previous.RUN, previous.JOIN, previous.PREV
BASE = previous.replay.HERE/'paid-venue-read-guard'
ARMS = previous.ARMS


def audit(paths):
    pinned = joblib.load(paths.reference)['rows']['train']
    if len(pinned) != 1834 or len({r['key'] for r in pinned}) != len(pinned):
        raise ValueError('The acceptance audit needs the frozen training roster')
    raw, acts, _ = read_split(paths.data, 'train')
    dialogues = {r['dialogue_id']: r for r in raw}
    results = []
    for r in pinned:
        d, t = r['key']
        prefix = JOIN.visible_prefix(dialogues[d], t)
        turns = dialogues[d]['turns']
        refs = release_values(turns[t])
        for (role, stamp), claim in accepted.accepted(prefix, r['fields']).items():
            actual = dict(log_fields(turns[stamp], acts[d][str(stamp)]))[role]
            results.append({'key': [d, t], 'read': [role, stamp], 'accepted': claim.name,
                            'factual_match': actual == claim.name, 'terminal_match': claim.name in refs[role],
                            'selected': r['fields'][r['controls']['frozen']] == (role, stamp)})
    return {'frames': len(pinned), 'witnesses': len(results), 'factual_matches': sum(r['factual_match'] for r in results),
            'terminal_matches': sum(r['terminal_match'] for r in results), 'records': results}


def replay(frame, public, prefix, section, messages, index, context, models, inherited, amendment):
    case = frame.case
    address = case.fields[index]
    actual = case.hidden[address]
    alphabet = set(case.priors[address][0])
    _, branches = PREV.read_scenarios(frame, public, prefix, section, messages, index, context, models)
    seen, changes, totals = set(), Counter(), np.zeros(3)
    for event, arms in branches:
        for value in RUN.response_values(event):
            if value in seen:
                raise ValueError('Repeated one-read response')
            seen.add(value)
            prior = inherited.apply(event, value, arms['candidate'])
            revised = amendment.apply(event, value, prior)
            if prior.world.plan != revised.world.plan:
                raise ValueError('The acceptance proof changed a source binding')
            before, after = (p.render(materialize(p.world, address, value)) for p in (prior, revised))
            diffs = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
            if diffs and diffs != [address[0]]:
                raise ValueError('The acceptance proof modified an unrelated slot')
            exact = tuple(all(v in ref for v, ref in zip(out, case.reference, strict=True)) for out in (before, after))
            copy = sum(s >= 0 and JOIN.signature(a) == s for s, a in zip(case.sources, prior.world.plan[3:], strict=True))
            mass = .75*(value == actual) + .25*(value in alphabet)/len(alphabet)
            totals += mass*np.array([*exact, copy])
            if diffs:
                role = address[0]
                changes[(before[role], after[role], *exact, value == actual)] += mass
    if seen != alphabet | {actual}:
        raise ValueError('The acceptance replay omitted a frozen response')
    return {'before': totals[[0, 2]].tolist(), 'after': totals[[1, 2]].tolist(),
            'edits': [{'before': a, 'after': b, 'old_exact': x, 'new_exact': y, 'factual': clean, 'mass': w}
                      for (a, b, x, y, clean), w in sorted(changes.items())]}


def verify_native(paths, models, parent, section, raw, frames, release, rows):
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
    proposed = accepted.Candidate(parent)
    for frame in frames:
        d, t = key = frame.case.dialogue, frame.case.turn
        row = changed.pop(key, None)
        if row is None:
            continue
        n = d.split(':', 1)[1]
        prefix = JOIN.visible_prefix(by_id[d], t)
        messages = release[n]['messages'][:t] if section == 'metadata' else ()
        args = frame, frame, prefix, embeddings[key], section, messages, models
        before = RUN.predict(*args, candidate=parent)
        after = RUN.predict(*args, candidate=proposed)
        for method, old in before['arms'].items():
            new = after['arms'][method]
            if method not in PREV.NATIVE_ARMS and old != new:
                raise ValueError('An independent comparator changed under the offer guard')
            if old['reads'] != new['reads'] or previous.branch_plans(old) != previous.branch_plans(new):
                raise ValueError('The native guard changed a historical read or its plan')
        paid, = after['arms']['candidate']['reads']
        poisoned = PREV.public_mutation(frame, paid)
        masked = RUN.predict(poisoned, poisoned, *args[2:], candidate=proposed)
        if masked['arms']['candidate'] != after['arms']['candidate']:
            raise ValueError('The offer guard used an unpaid value or a hidden label')
        truth = PREV.scoring.english_frames(release, {n: {t}})[n, None, t]
        scores = previous.replay.grounded.native_scores(after, section, frame, truth)
        for method, native in zip(ARMS, PREV.NATIVE_ARMS, strict=True):
            np.testing.assert_allclose(scores[native], previous.points(row, method), atol=PREV.EPS, rtol=0.)
    if changed:
        raise ValueError('The native offer regression skipped audited branches')
    return checked


def run(paths):
    if paths.output.exists():
        raise ValueError('Use a new acceptance evaluation path')
    models, parent = guarded.load_models(paths)
    training = audit(paths)
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'stage': 'accepted_offer_training_audit', 'source': sha(accepted.__file__), 'driver': sha(__file__),
                       'parent': sha(BASE/'freeze.json'), 'training': training, 'read_budget': 1, 'noise': .25})
    print({k: v for k, v in training.items() if k != 'records'}, flush=True)
    baseline = RUN.intake.read(BASE/'development.json')
    if baseline['freeze'] != sha(BASE/'freeze.json') or baseline['stage'] != 'paid_venue_compatible_read_development':
        raise ValueError('Expected the frozen development decoder')
    ceiling_path = BASE.parent/'guarded-address-ceiling'/'ceiling.json'
    ceiling = RUN.intake.read(ceiling_path)
    if ceiling['guarded_development'] != sha(BASE/'development.json'):
        raise ValueError('The address and closure diagnosis used a different baseline')
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    selections = RUN.intake.read(PREV.SELECTIONS)['groups']
    parser, _, _, selector, reader = models.fitted[:5]
    family = ceiling['family'] + 2*len(baseline['groups'])*len(PREV.CONTROLS)
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        known = {tuple(r['key']): r for r in baseline['groups'][section]['records']}
        fixed = {tuple(r['key']): r for r in selections[section]['records']}
        rows = []
        for frame in frames:
            case = frame.case
            d, t = key = case.dialogue, case.turn
            old, original = known.pop(key), fixed.pop(key)
            prefix = JOIN.visible_prefix(by_id[d], t)
            addresses = {m: original['choices'][choice] for m, choice in previous.READERS.items()}
            if list(case.fields[addresses['candidate']]) != old['read'] or [list(q) for q in case.fields] != original['legal']:
                raise ValueError('The audited historical read menu changed')
            proofs = accepted.accepted(prefix, tuple(case.fields[i] for i in addresses.values()))
            traces = {}
            if proofs:
                public = parent.public_frame(frame)
                context = PREV.COMBO.context(public, prefix, section, models)
                messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                index, inherited = parent.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
                if index != addresses['candidate']:
                    raise ValueError('The frozen candidate selected a different address')
                new = accepted.Edits(proofs)
                addressed = {i: replay(frame, public, prefix, section, messages, i, context, models, inherited, new)
                             for i in sorted(set(addresses.values())) if case.fields[i] in proofs}
                traces = {m: addressed[i] for m, i in addresses.items() if i in addressed}
            scores = {m: previous.points(old, m) for m in ARMS}
            for m, result in traces.items():
                np.testing.assert_allclose(scores[m], result['before'], atol=PREV.EPS, rtol=0.)
                scores[m] = result['after']
            controls = dict(old['controls'], parent=old['candidate'], shared_ec2=scores['shared_ec2'], shared_mi=scores['shared_mi'])
            rows.append({'key': key, 'read': old['read'], 'endpoints': old['endpoints'], 'candidate': scores['candidate'],
                         'controls': controls, 'witness_arms': list(traces), 'changes': {m: r['edits'] for m, r in traces.items() if r['edits']}})
        if known or fixed:
            raise ValueError('The original development roster changed')
        result = PREV.summarize(rows, family)
        result['witness_frames'] = sum(bool(r['witness_arms']) for r in rows)
        result['native_verified'] = verify_native(paths, models, parent, section, raw, frames, release, rows)
        groups[section] = {'summary': result, 'records': rows}
        print(section, result, flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'accepted_offer_development', 'family': family,
                                                  'freeze': sha(lock), 'parent': sha(BASE/'development.json'),
                                                  'ceiling_diagnostic': sha(ceiling_path), 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        cli.add_argument('--'+key, required=True, type=Path)
    run(cli.parse_args())
