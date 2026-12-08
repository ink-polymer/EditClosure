"""Test a joint activity prior and a bounded, diverse one-read state portfolio."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_guard as guard
from .edit_closure_copy_rank import fit_reranker, frame_view
from .edit_closure_entities import canonical
from .edit_closure_entity_belief import World, valid
from .edit_closure_open_replan import opening
from .edit_closure_open_spans import visible_prefix


reader = guard.reader
SLOT_COUNT = len(reader.SLOTS)
BITS = 1 << np.arange(SLOT_COUNT)
MASKS = np.asarray([[(i & int(bit)) != 0 for bit in BITS] for i in range(2**SLOT_COUNT)])
NAME_LIMIT = 5
MASK_LIMIT = 10
PER_MASK = 3
OPEN_PER_ADDRESS = 12
JOINT_WEIGHT = .65
COMPARISONS = {'closed_vs_previous': ('closed', 'previous'), 'closed_vs_ec2': ('closed', 'ec2'),
               'closed_vs_independent': ('closed', 'independent'), 'closed_vs_mi': ('closed', 'mi'),
               'closed_vs_same_read_independent': ('closed', 'same_read_independent')}


def fit_masks(rows, scaler):
    x = [reader.feature_reader(raw, visible_prefix(raw.dialogue, raw.turn.timestamp)) for raw in rows]
    labels = [sum(int(bit) for bit, gold in zip(BITS, raw.turn.reference, strict=True) if '' not in gold)
              for raw in rows]
    return LogisticRegression(C=.05, max_iter=350).fit(scaler.transform(x), labels)


def mask_mass(activity, x, model):
    factors = np.where(MASKS, activity, 1.-activity)
    mass = (1.-JOINT_WEIGHT)*np.prod(factors, axis=1)
    mass[model.classes_] += JOINT_WEIGHT*model.predict_proba(x)[0]
    return mass


def literal_options(names, scores, requests):
    options = []
    for weights in scores:
        chosen = [i for i in np.argsort(-weights, kind='stable') if names[i]][:NAME_LIMIT]
        options.append({names[i]: float(weights[i]) for i in chosen})
    for side, req in enumerate(requests, 3):
        if req is None:
            continue
        candidates = options[side]
        strength = max(candidates.values(), default=1.)
        if req.name is not None:
            candidates[req.name] = max(candidates.get(req.name, 0.), .90*strength)
        if req.domain is not None:
            peers = tuple(options[req.domain].items())[:3]
            best = max((w for _, w in peers), default=1.)
            for name, weight in peers:
                candidates[name] = max(candidates.get(name, 0.), .65*strength*weight/best)
    return tuple({v: w/sum(p.values()) for v, w in p.items()} for p in options)


def portfolio(fields, choices, masks, requests, prefix):
    possible_mask = [(i, p) for i, p in enumerate(masks)
                     if all(value or not enabled for value, enabled in zip(choices, MASKS[i], strict=True))]
    # Reserve a few high-probability states per activity mask and always include the empty state.
    possible_mask.sort(key=lambda item: (-item[1], item[0]))
    selected_masks = dict(possible_mask[:MASK_LIMIT])
    selected_masks[0] = masks[0]
    fixed = []
    for label, probability in selected_masks.items():
        groups = [tuple(slot.items()) if on else ((None, 1.),)
                  for slot, on in zip(choices, MASKS[label], strict=True)]
        candidates = [(tuple(v for v, _ in row), float(probability*np.prod([w for _, w in row])))
                      for row in product(*groups)]
        candidates.sort(key=lambda x: -x[1])
        fixed.extend(candidates[:PER_MASK])
    fixed.sort(key=lambda x: -x[1])
    worlds = {plan: World(reader.resolve(plan, {}), (), plan, max(1e-15, mass)) for plan, mass in fixed}
    text = {when: ' '+canonical(line)+' ' for when, _, line in prefix}
    for q in fields:
        # A legal field can feed its own slot, an endpoint with a typed prior mention,
        # or an endpoint whose candidate name occurs at this public address.
        domain, when = q
        consumers = {domain: .22}
        for i, req in enumerate(requests, 3):
            strength = max((w for v, w in choices[i].items() if ' '+v+' ' in text[when]), default=0.)
            if req is not None and req.domain == domain and when < req.when:
                strength = max(strength, .65)
            if strength > 0.:
                consumers[i] = .62*strength
        indices = tuple(consumers)
        open_worlds = {}
        for flag in range(1, 1 << len(indices)):
            bound = frozenset(i for j, i in enumerate(indices) if flag & (1 << j))
            strength = np.prod([consumers[i] for i in bound])
            for plan, _ in fixed:
                updated = tuple(q if i in bound else v for i, v in enumerate(plan))
                row_mask = sum(int(bit) for bit, v in zip(BITS, updated, strict=True) if v is not None)
                mass = float(masks[row_mask]*strength*np.prod([choices[i][v] for i, v in enumerate(plan)
                                                             if i not in bound and v is not None]))
                open_worlds[updated] = max(open_worlds.get(updated, 0.), mass)
        assigned = ((q, (reader.OPEN, q)),)
        for plan, mass in sorted(open_worlds.items(), key=lambda item: -item[1])[:OPEN_PER_ADDRESS]:
            worlds[plan] = World(reader.resolve(plan, dict(assigned)), assigned, plan, max(1e-15, mass))
    return tuple(worlds.values())


def prepare(raw, extractor, fitted, joint, parser):
    fields = raw.fields
    prefix = visible_prefix(raw.dialogue, raw.turn.timestamp)
    x = fitted['scaler'].transform(reader.feature_reader(raw, prefix)[None])
    activity = np.asarray([head.predict_proba(x)[0, 1] for head in fitted['activity']])
    masks = mask_mass(activity, x, joint)
    requests = guard.parse_routes(prefix)
    names, features = extractor.features(prefix)
    choices = literal_options(names, [head.predict_proba(features)[:, 1] for head in fitted['ranks']], requests)
    marginals = masks @ MASKS
    worlds = portfolio(fields, choices, masks, requests, prefix)
    options = [{None: 1.-p, **{v: p*w for v, w in slot.items()}} for p, slot in zip(marginals, choices, strict=True)]
    priors = {q: reader.prior(raw.public[q], parser['routes']['vocab'][q[0]], .9) for q in fields}
    details = np.asarray([guard.paid.plan_features(w, marginals, options) for w in worlds])
    case = reader.ReplanCase(raw.key[0], raw.key[1], priors, fields, worlds, details, raw.turn.reference,
                            {q: raw.hidden[q] for q in fields}, (-1, -1))
    config = {'prior': reader.ProposalPrior(), 'trust': parser['trust'], 'guard': ('any', 0.)}
    return frame_view(case, raw.turn, config, guard.NOISE), marginals, requests, choices, names


def audit(raw, ranked, options, names, previous, clean, q):
    case = ranked.case
    target = case.reference
    text = [' '+canonical(line)+' ' for _, _, line in visible_prefix(raw.dialogue, case.turn)]
    literal = any(opening(w) is None and valid(w.answer, target) for w in case.worlds)
    upper = guard.ceiling(raw, case.worlds, case.fields, case.priors)
    # A shadow view that restricts the upper bound to the one address actually selected.
    compatible = tuple(w for w in case.worlds if opening(w) in (None, q))
    selected = guard.ceiling(raw, compatible, (q,), case.priors)
    active = []
    for i, labels in enumerate(target):
        if '' in labels:
            continue
        spoken = any(' '+v+' ' in line for v in labels for line in text)
        paid = any(raw.hidden[f] in labels for f in case.fields if i >= 3 or i == f[0])
        active.append({'slot': i, 'verbatim': spoken, 'span': any(v in labels for v in names),
                       'paid': paid, 'portfolio': bool(labels.intersection(options[i])),
                       'previous_portfolio': any(w.answer[i] in labels and opening(w) is None for w in previous.case.worlds),
                       'joint_literal_support': any(w.answer[i] in labels and opening(w) is None for w in case.worlds)})
    if int(valid(clean, target)) > selected[1] or selected[1] > upper[1]:
        raise ValueError('Observed result violates the matched one-read support envelope')
    return {'old_support': guard.ceiling(raw, previous.case.worlds, case.fields, case.priors),
            'literal': literal, 'best_address_upper': upper, 'selected_address_upper': selected, 'active': active,
            'worlds': len(case.worlds)}


def fold(train, held, old, extractor, parser):
    fitted = reader.fit(train, extractor)
    joint = fit_masks(train, fitted['scaler'])
    candidates = [prepare(raw, extractor, fitted, joint, parser)[0] for raw in train]
    reranker, pairs = fit_reranker(candidates, parser['trust'], guard.NOISE)
    records = []
    for raw in held:
        ranked, activity, requests, options, names = prepare(raw, extractor, fitted, joint, parser)
        previous = guard.make_frame(raw, extractor, fitted, parser, True)[0]
        base = old[raw.key]
        scores = guard.evaluate(ranked, (activity, requests), reranker, parser['trust'])[1]
        address = scores['fields']['closed']
        if base['legal'] != [list(q) for q in ranked.case.fields] or any(q[1] >= raw.turn.timestamp for q in ranked.case.fields):
            raise ValueError('A policy changed the original public address window')
        clean = scores['clean_selected']
        diagnostics = audit(raw, ranked, options, names, previous, clean, address)
        np.testing.assert_allclose(diagnostics['old_support'], base['support'][1]['upper'], rtol=0., atol=1e-12)
        if scores['scores']['closed'][0] > diagnostics['selected_address_upper'][0]+1e-12:
            raise ValueError('One-read expected result exceeds its own address envelope')
        records.append({'key': raw.key, 'active': base['active'], 'addresses': ranked.case.fields,
                        'scores': {**scores['scores'], 'previous': base['variants']['new_candidates_and_guard']['scores']['closed']},
                        'reads': scores['fields'], 'clean': clean, 'reference': base['reference'], 'audit': diagnostics})
    return records, pairs


def summarize(rows):
    result = {}
    for cohort, screen in (('full', lambda r: True), ('active', lambda r: r['active'] > 0),
                           ('multi_active', lambda r: r['active'] >= 2), ('empty', lambda r: not r['active'])):
        chosen = [r for r in rows if screen(r)]
        values = {name: np.asarray([r['scores'][name] for r in chosen]) for name in (*guard.ARMS, 'previous')}
        differences = np.column_stack([values[a]-values[b] for a, b in COMPARISONS.values()])
        differences[np.abs(differences) < 1e-12] = 0.
        counts, totals = reader.previous.independent_units([r['key'] for r in chosen], differences)
        bands = reader.previous.intervals(counts, totals)
        envelope = {name: (100*np.asarray([r['audit'][name] for r in chosen]).mean(axis=0)).tolist()
                    for name in ('old_support', 'best_address_upper', 'selected_address_upper')}
        reasons = Counter()
        slots = [Counter() for _ in reader.SLOTS]
        for r in chosen:
            audit = r['audit']
            if r['scores']['closed'][1]:
                reasons['correct'] += 1
            elif audit['selected_address_upper'][1]:
                reasons['available_at_selected_address'] += 1
            elif audit['best_address_upper'][1]:
                reasons['available_only_at_other_address'] += 1
            else:
                reasons['outside_all_one_read_plans'] += 1
            for s in audit['active']:
                dest = slots[s['slot']]
                dest.update({k: int(v) for k, v in s.items() if k != 'slot'})
                dest['active'] += 1
                dest['no_verbatim_or_compatible_clean_read'] += not (s['verbatim'] or s['paid'])
        panel = {'frames': len(chosen), 'dialogues': len(counts),
                 'scores_percent': {m: (100*v.mean(axis=0)).tolist() for m, v in values.items()},
                 'paired_pp': dict(zip(COMPARISONS, bands.tolist(), strict=True)), 'envelopes_percent': envelope,
                 'clean_failures': dict(reasons), 'active_slot_counts': dict(zip(reader.SLOTS, slots, strict=True))}
        result[cohort] = panel
        print(cohort, panel, flush=True)
    return result


def run(paths):
    parent_file = paths.original_guard/'freeze.json'
    parent = reader.read(parent_file)
    roster_file = paths.split/'roster.json'
    reader_file = paths.reader_run/'freeze.json'
    if (parent['source'] != sha(guard.__file__) or parent['split'] != sha(roster_file) or parent['parent'] != sha(reader_file)
            or reader.read(reader_file)['parser'] != sha(reader.PARSER) or parent['rate'] != .25 or parent['read_budget'] != 1):
        raise ValueError('The frozen original guard or its input has changed')
    parser = joblib.load(reader.PARSER)
    rows = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(roster_file), parser))
    groups = [r.key[0] for r in rows]
    folds = list(GroupKFold(guard.FOLDS).split(rows, groups=groups))
    manifest = [{'fit': sorted({groups[i] for i in a}), 'held_out': sorted({groups[i] for i in b})} for a, b in folds]
    if len(rows) != 1834 or manifest != parent['folds']:
        raise ValueError('The original supervision or pre-existing fold assignments changed')
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    controls = [paths.original_guard/f'fold-{i}.json' for i in range(1, len(folds)+1)]
    atomic_json(lock, {'source': sha(__file__), 'parent': sha(parent_file), 'controls': [sha(f) for f in controls],
                       'stage': 'grouped_crossfit_training_development', 'read_budget': 1, 'noise': .25,
                       'blends': [JOINT_WEIGHT, guard.paid.BLEND], 'caps': [NAME_LIMIT, MASK_LIMIT, PER_MASK, OPEN_PER_ADDRESS],
                       'ci_family': reader.previous.FAMILY, 'folds': manifest})
    all_records = []
    for i, ((train, held), book) in enumerate(zip(folds, controls, strict=True), 1):
        control = reader.read(book)
        old = {tuple(r['key']): r for r in control['records']}
        if control['freeze'] != sha(parent_file) or set(old) != {rows[j].key for j in held}:
            raise ValueError('Inconsistent frozen baseline fold')
        print('fitting held-out fold', i, len(train), len(held), flush=True)
        extract = reader.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
        new, pairs = fold([rows[j] for j in train], [rows[j] for j in held], old, extract, parser)
        atomic_json(paths.output/f'fold-{i}.json', {'freeze': sha(lock), 'training_pairs': pairs, 'records': new})
        all_records.extend(new)
        print('sealed held-out fold', i, len(new), 'frames with', pairs, 'training pairs', flush=True)
    atomic_json(paths.output/'results.json', {'freeze': sha(lock), 'scored_frames': len(all_records), 'panels': summarize(all_records)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'reader_run', 'original_guard', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
