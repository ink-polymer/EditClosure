"""Diagnose state errors at the actual paid field on the original development groups."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_open_replan import materialize, opening
from benchmarks.edit_closure_recombination import can_assemble
from benchmarks.results.edit_closure_blind_intake_20261126 import english_joint_route_rank as joint
from experiments.io import atomic_json, sha


COMBO, JOIN, RUN = joint.COMBO, joint.JOIN, joint.RUN
EPS = joint.EPS
VENUES = range(3)
ENDPOINTS = range(3, 5)


def classify(start, pools, references, source_targets):
    """Check gold reachability via closure without using gold to choose a predictor."""
    wrong = tuple(i for i, ((_, _, view), ref) in enumerate(zip(start, references, strict=True)) if view not in ref)
    wanted = (-1, -1, -1, *source_targets)
    protected = tuple(target >= 0 and JOIN.signature(atom) == target
                      for (atom, _, _), target in zip(start, wanted, strict=True))
    gold = [tuple(x for x in opts if x[2] in ref) for opts, ref in zip(pools, references, strict=True)]
    missing = tuple(i for i in wrong if not gold[i])
    if not wrong:
        return wrong, missing, 'exact', True, True
    if missing:
        return wrong, missing, 'missing_value', False, False

    def feasible(consider, preserve):
        donors = []
        for i, opts in enumerate(gold):
            slots = (x for x in opts if i in consider or x[2] == start[i][2])
            donors.append({(a, v) for a, v, _ in slots
                           if not preserve or not protected[i] or JOIN.signature(a) == wanted[i]})
        return can_assemble(donors, [{v for _, v in d} for d in donors])[1]

    if not feasible(range(5), False):
        return wrong, missing, 'shared_address_conflict', False, False
    safe = feasible(range(5), True)
    if not safe:
        return wrong, missing, 'correct_copy_conflict', True, False
    venue = feasible(VENUES, True)
    route = feasible(ENDPOINTS, True)
    return wrong, missing, 'venue_values' if venue else 'endpoint_values' if route else 'joint_values', True, True


def evaluate(frame, prefix, section, messages, q, context, models):
    public = COMBO.replay.public_plan.public_frame(frame)
    truth = frame.case
    key = truth.dialogue, truth.turn
    decoder, spans, hints, typed, matrix, _ = context
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    legal = set(public.case.fields)
    paid = public.case.fields[q]
    assert all(a[1] < key[1] for a in legal)
    actual = truth.hidden[paid]
    labelled = COMBO.replay.add_label(public, paid, actual)
    update = JOIN.OpenUpdate(JOIN.StateCorrection(labelled, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    joined = JOIN.record(labelled, update, opened, guard, paid, matrix[q], typed, spans, section)
    pools = {value: row for row in joined.scenarios for value in RUN.response_values(row)}
    view = RUN.RAW.bundle(joined, (-1, -1), prefix, {'fields': public.case.fields, 'controls': {'frozen': q}}, models.route)
    lines = {t: RUN.TRANSPORT.old.canonical(text) for t, _, text in prefix}
    pair = COMBO.binding.evidence(prefix, public.case.fields, lines, models.route[0])
    _, offers = COMBO.binding.route.proven_venues(prefix, public.case.fields, lines, models.route[0]) if pair else ({}, {})
    alphabet = set(public.case.priors[paid][0])
    seen, outcomes = set(), Counter()
    expected = np.zeros(2)
    clean = None
    for event, versions in RUN.route_worlds(view, key, paid, messages, models):
        for response in RUN.response_values(event):
            if response in seen:
                raise ValueError(f'Repeated response at {key}')
            seen.add(response)
            observed = replace(event, response=response)
            anchor = versions['candidate']
            if pair:
                proposal = COMBO.binding.apply(observed, anchor, pair, lines, same_values=True, offers=offers)
                anchor = COMBO.preserve_sources(observed, anchor, proposal, legal)
            if opening(anchor.world) not in (None, paid):
                raise ValueError('A branch requires a second read')
            raw = materialize(anchor.world, paid, response)
            shown = anchor.render(raw)
            start = tuple(zip(anchor.world.plan, raw, shown, strict=True))
            row = pools[response]
            options = []
            for incumbent, variants in zip(start, row.pools, strict=True):
                slot = {incumbent}
                for atom, raw_value in variants:
                    if isinstance(atom, tuple) and atom not in legal:
                        continue
                    value = response if atom == paid and raw_value == row.response else raw_value
                    slot.add((atom, value, value))
                options.append(slot)
            diagnosis = classify(start, options, truth.reference, truth.sources)
            copy_score = sum(g >= 0 and g == JOIN.signature(a) for g, a in zip(truth.sources, anchor.world.plan[3:], strict=True))
            point = int(diagnosis[2] == 'exact'), copy_score
            weight = .25*(response in alphabet)/len(alphabet)+.75*(response == actual)
            expected += weight*np.asarray(point)
            outcomes[diagnosis] += weight
            if response == actual:
                clean = {'wrong': diagnosis[0], 'absent': diagnosis[1], 'reason': diagnosis[2],
                         'displayed': shown, 'references': [sorted(ref) for ref in truth.reference],
                         'plan': anchor.world.plan}
    if seen != alphabet | {actual} or clean is None or abs(sum(outcomes.values())-1.) > EPS:
        raise ValueError(f'Incomplete response law at {key}')
    return {'key': key, 'read': paid, 'expected': expected.tolist(), 'clean': clean,
            'branches': [{'wrong': w, 'absent': a, 'reason': r, 'closed': c, 'copy_preserved': p, 'mass': mass}
                         for (w, a, r, c, p), mass in sorted(outcomes.items())]}


def summarize(rows):
    reasons, missed, absent = Counter(), Counter(), Counter()
    for row in rows:
        for branch in row['branches']:
            weight = branch['mass']
            reasons[branch['reason']] += weight
            for slot in branch['wrong']:
                missed[slot] += weight
            for slot in branch['absent']:
                absent[slot] += weight
    return {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'reason_mass': dict(reasons),
            'wrong_slots_mass': dict(missed), 'missing_options_mass': dict(absent)}


def run(paths):
    for name, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                      'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                      'training': 'edit_closure_venue_crossfit_20261124/development.json',
                      'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, name, RUN.BASE/rel)
    models = COMBO.replay.load(paths)
    parser, _, _, frozen, reader = models.fitted[:5]
    dev = RUN.intake.read(joint.DEV)
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, frozen, reader['vectorizer']):
        dialogues = {d['dialogue_id']: d for d in raw}
        locked = {tuple(r['key']): r for r in dev['groups'][section]['records']}
        rows = []
        for i, frame in enumerate(frames, 1):
            d, t = frame.case.dialogue, frame.case.turn
            prior = locked.pop((d, t))
            prefix = JOIN.visible_prefix(dialogues[d], t)
            messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            if [list(a) for a in frame.case.fields] != prior['legal']:
                raise ValueError('The original development address menu changed')
            context = COMBO.context(COMBO.replay.public_plan.public_frame(frame), prefix, section, models)
            row = evaluate(frame, prefix, section, messages, prior['choices']['guarded_copy'], context, models)
            np.testing.assert_allclose(row['expected'], prior['expected']['guarded_copy_bound'], atol=EPS, rtol=0.)
            rows.append(row)
            if i % 50 == 0 or i == len(frames):
                print(section, i, '/', len(frames), flush=True)
        if locked:
            raise ValueError('The original development roster changed')
        summary = summarize(rows)
        print(section, summary, flush=True)
        groups[section] = {'summary': summary, 'records': rows}
    atomic_json(paths.output, {'stage': 'development_fixed_read_terminal_ceiling', 'source': sha(__file__),
                              'input': sha(joint.DEV), 'read_budget': 1, 'noise': .25, 'groups': groups})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('data', 'features', 'weights', 'cache', 'output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    run(parser.parse_args())
