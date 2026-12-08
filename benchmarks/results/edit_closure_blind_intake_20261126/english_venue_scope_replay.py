"""Replay venue confirmation on the archived training and development inputs."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_venue_scope as method
from benchmarks.results.edit_closure_blind_intake_20261126 import english_terminal_ceiling as prior
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import atomic_json, sha


COMBO, JOIN, RUN = prior.COMBO, prior.JOIN, prior.RUN
EPS = prior.EPS
READERS = ('guarded_copy', 'ec2', 'mi')
CONTROLS = ('guarded_copy_bound', 'ec2_bound', 'mi_bound', 'ec2_scoped', 'mi_scoped',
            'independent', 'fixed_plan', 'trippy_mpnet')


def evidence(prefix, fields, models):
    grounded = method.grounding.evidence(prefix, fields, models.route[0])
    return method.scopes(prefix, fields, grounded)


def training(paths, models, vocabulary):
    counts, rows = Counter(), []
    parser, _, _, frozen, reader = models.fitted[:5]
    for _, _, raw, frames in JOIN.old.partitions(paths, 'train', parser, frozen, reader['vectorizer']):
        dialogues = {d['dialogue_id']: d for d in raw}
        for frame in frames:
            case = frame.case
            prefix = JOIN.visible_prefix(dialogues[case.dialogue], case.turn)
            selected, adjacent = evidence(prefix, case.fields, models)
            counts['frames'] += 1
            for role in sorted(adjacent):
                confirmed = selected[role]
                candidate = method.spelling(confirmed.surface, vocabulary[role], role, models.catalog)
                gold = case.reference[role]
                hit = candidate in gold
                counts['supported_by_nearby_episode'] += 1
                counts['matches_training_slot'] += hit
                rows.append({'key': [case.dialogue, case.turn], 'role': role, 'name': candidate,
                             'offer': confirmed.address, 'matches_training_slot': hit})
    if counts['frames'] != 1834:
        raise ValueError('The original training roster changed')
    return {'counts': dict(counts), 'rows': rows}


def replay_address(frame, prefix, section, messages, q, context, models, scope, vocabulary):
    public = COMBO.replay.public_plan.public_frame(frame)
    truth = frame.case
    key = truth.dialogue, truth.turn
    decoder, spans, hints, typed, matrix, _ = context
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    legal = set(public.case.fields)
    paid = public.case.fields[q]
    actual = truth.hidden[paid]
    labelled = COMBO.replay.add_label(public, paid, actual)
    update = JOIN.OpenUpdate(JOIN.StateCorrection(labelled, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    joined = JOIN.record(labelled, update, opened, guard, paid, matrix[q], typed, spans, section)
    view = RUN.RAW.bundle(joined, (-1, -1), prefix, {'fields': public.case.fields, 'controls': {'frozen': q}}, models.route)
    lines = {t: RUN.TRANSPORT.old.canonical(text) for t, _, text in prefix}
    pair = COMBO.binding.evidence(prefix, public.case.fields, lines, models.route[0])
    _, offers = COMBO.binding.route.proven_venues(prefix, public.case.fields, lines, models.route[0]) if pair else ({}, {})
    alphabet = set(public.case.priors[paid][0])
    states, changes = {}, Counter()
    for event, versions in RUN.route_worlds(view, key, paid, messages, models):
        for response in RUN.response_values(event):
            if response in states:
                raise ValueError(f'Repeated response at {key}')
            observed = replace(event, response=response)
            anchor = versions['candidate']
            if pair:
                proposal = COMBO.binding.apply(observed, anchor, pair, lines, same_values=True, offers=offers)
                anchor = COMBO.preserve_sources(observed, anchor, proposal, legal)
            scored = method.apply(observed, anchor, scope, vocabulary, models.catalog)
            before, after = (COMBO.binding.observe(x, observed) for x in (anchor, scored))
            if (before[3:] != after[3:] or anchor.world.plan[3:] != scored.world.plan[3:]
                    or method.opening(scored.world) not in (None, paid)
                    or any(a != b and isinstance(b, tuple) and b not in legal
                           for a, b in zip(anchor.world.plan, scored.world.plan, strict=True))):
                raise ValueError('The venue update changed the endpoint plan or required a second read')
            a, b = (int(all(v in ref for v, ref in zip(s, truth.reference, strict=True))) for s in (before, after))
            copy = sum(g >= 0 and g == JOIN.signature(x) for g, x in zip(truth.sources, scored.world.plan[3:], strict=True))
            states[response] = (a, b, copy)
            if before != after:
                changes[before, after, a, b] += int(response in alphabet)
                if response == actual:
                    changes[before, after, a, b, 'actual'] += 1
    if states.keys() != alphabet | {actual}:
        raise ValueError(f'Incomplete response law at {key}')
    score = .75*np.asarray(states[actual]) + .25*np.mean([states[v] for v in sorted(alphabet)], axis=0)
    edits = []
    for key, count in sorted(changes.items()):
        if len(key) != 4:
            continue
        before, after, a, b = key
        mass = .25*count/len(alphabet)+.75*changes.get((*key, 'actual'), 0)
        edits.append({'before': before, 'after': after, 'state_before': a, 'state_after': b, 'mass': mass})
    return {'read': paid, 'original': score[[0, 2]].tolist(), 'scoped': score[[1, 2]].tolist(),
            'exact_clean': list(states[actual]), 'edits': edits}


def summarize(rows, family):
    values = np.asarray([[r['candidate'], *(r['controls'][m] for m in CONTROLS)] for r in rows])
    delta = values[:, :1] - values[:, 1:]
    delta[abs(delta) < EPS] = 0.
    bands = intervals(rows, delta, family).transpose(1, 2, 0)
    counts = len(rows), sum(r['endpoints'] for r in rows)
    return {'accuracy_pct': dict(zip(('scoped', *CONTROLS), (100.*values.sum(axis=0)/counts).tolist(), strict=True)),
            'delta_pp': dict(zip(CONTROLS, bands.tolist(), strict=True)),
            'fixes': int(np.count_nonzero(delta[:, 0, 0] > EPS)),
            'regressions': int(np.count_nonzero(delta[:, 0, 0] < -EPS))}


def run(paths):
    for name, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                      'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                      'training': 'edit_closure_venue_crossfit_20261124/development.json',
                      'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, name, RUN.BASE/rel)
    models = COMBO.replay.load(paths)
    parser, _, _, frozen, reader = models.fitted[:5]
    vocabulary = method.normalized_names(models.route[0])
    paths.output.mkdir()
    training_path = paths.output/'training.json'
    freeze_path = paths.output/'freeze.json'
    trained = training(paths, models, vocabulary)
    atomic_json(training_path, trained)
    print('training confirmations', trained['counts'], flush=True)
    atomic_json(freeze_path, {'implementation': sha(method.__file__), 'driver': sha(__file__), 'training': sha(training_path),
                              'original_policy': sha(prior.joint.DEV), 'mpnet': parser['weight_sha'], 'read_budget': 1,
                              'noise': .25, 'fit_parameters': 0})
    dev = RUN.intake.read(prior.joint.DEV)
    family = dev['family'] + 2*len(dev['groups'])*len(CONTROLS)
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, frozen, reader['vectorizer']):
        dialogues = {d['dialogue_id']: d for d in raw}
        remaining = {tuple(r['key']): r for r in dev['groups'][section]['records']}
        rows = []
        for i, frame in enumerate(frames, 1):
            d, t = frame.case.dialogue, frame.case.turn
            old = remaining.pop((d, t))
            prefix = JOIN.visible_prefix(dialogues[d], t)
            if [list(a) for a in frame.case.fields] != old['legal'] or any(a[1] >= t for a in frame.case.fields):
                raise ValueError('The original legal address menu changed')
            scope = evidence(prefix, frame.case.fields, models)
            read_ids = {m: old['choices'][m] for m in READERS}
            variants = {}
            if scope[1]:
                messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                context = COMBO.context(COMBO.replay.public_plan.public_frame(frame), prefix, section, models)
                for q in sorted(set(read_ids.values())):
                    variants[q] = replay_address(frame, prefix, section, messages, q, context, models, scope, vocabulary)
            scoped = {}
            for name, q in read_ids.items():
                base = old['expected'][name+'_bound']
                current = variants.get(q)
                if current is not None:
                    np.testing.assert_allclose(current['original'], base, atol=EPS, rtol=0., err_msg=str((d, t, name)))
                scoped[name] = current['scoped'] if current is not None else base
            refs = {m: old['expected'][m] for m in CONTROLS if not m.endswith('_scoped')}
            refs.update(ec2_scoped=scoped['ec2'], mi_scoped=scoped['mi'])
            rows.append({'key': [d, t], 'endpoints': old['endpoints'], 'read': old['legal'][read_ids['guarded_copy']],
                         'controls': refs, 'candidate': scoped['guarded_copy'], 'replays': variants,
                         'confirmed': [scope[0][r].address for r in sorted(scope[1])]})
            if i % 50 == 0 or i == len(frames):
                print(section, i, '/', len(frames), flush=True)
        if remaining:
            raise ValueError('The original development roster changed')
        measures = summarize(rows, family)
        print(section, measures, flush=True)
        groups[section] = {'summary': measures, 'records': rows}
    atomic_json(paths.output/'development.json', {'stage': 'development_venue_scope', 'freeze': sha(freeze_path),
                                                'family': family, 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    run(cli.parse_args())
