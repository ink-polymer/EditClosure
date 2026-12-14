"""Replay relative-venue fills on the original development groups and controls."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_relative_slot_fill as fill
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_venue_scope_replay as previous
from benchmarks.replays.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import atomic_json, sha


COMBO, JOIN, RUN = previous.COMBO, previous.JOIN, previous.RUN
HERE = artifact_path(__file__).parent
BASE = HERE/'venue-scope'
VARIANTS = ('legacy', 'exact_witness')
CONTROLS = ('previous', 'ec2_scoped', 'mi_scoped', 'ec2_shared', 'mi_shared', 'independent', 'fixed_plan', 'trippy_mpnet')
EPS = previous.EPS


def branches(frame, prefix, section, messages, q, context, models):
    public = COMBO.replay.public_plan.public_frame(frame)
    decoder, spans, hints, typed, matrix, _ = context
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    fields = public.case.fields
    paid = fields[q]
    actual = frame.case.hidden[paid]
    labelled = COMBO.replay.add_label(public, paid, actual)
    update = JOIN.OpenUpdate(JOIN.StateCorrection(labelled, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    joined = JOIN.record(labelled, update, opened, guard, paid, matrix[q], typed, spans, section)
    view = RUN.RAW.bundle(joined, (-1, -1), prefix, {'fields': fields, 'controls': {'frozen': q}}, models.route)
    key = public.case.dialogue, public.case.turn
    lines = {t: RUN.TRANSPORT.old.canonical(text) for t, _, text in prefix}
    pair = COMBO.binding.evidence(prefix, fields, lines, models.route[0])
    _, offers = COMBO.binding.route.proven_venues(prefix, fields, lines, models.route[0]) if pair else ({}, {})
    for event, versions in RUN.route_worlds(view, key, paid, messages, models):
        for response in RUN.response_values(event):
            observed = replace(event, response=response)
            anchor = versions['candidate']
            if pair:
                proposal = COMBO.binding.apply(observed, anchor, pair, lines, same_values=True, offers=offers)
                anchor = COMBO.preserve_sources(observed, anchor, proposal, fields)
            yield observed, anchor


def replay(frame, prefix, section, messages, q, context, models, scope, vocab, predictions, legacy):
    truth = frame.case
    paid = truth.fields[q]
    factual = truth.hidden[paid]
    alphabet = set(truth.priors[paid][0])
    states, writes = {}, Counter()
    for event, anchor in branches(frame, prefix, section, messages, q, context, models):
        response = event.response
        if response in states:
            raise ValueError('Repeated read response')
        anchor = previous.method.apply(event, anchor, scope, vocab, models.catalog)
        plans = [anchor, *(fill.apply(event, anchor, prefix, truth.fields, predictions, legacy, exact_witness=mode)
                           for mode in (False, True))]
        answers = [fill.observe(p, event) for p in plans]
        if any(p.world.plan[3:] != anchor.world.plan[3:] or s[3:] != answers[0][3:]
               or fill.opening(p.world) not in (None, paid) for p, s in zip(plans, answers, strict=True)):
            raise ValueError('An amendment changed the endpoint plan or required another read')
        scores = tuple(int(all(v in ref for v, ref in zip(s, truth.reference, strict=True))) for s in answers)
        copy = sum(g >= 0 and g == JOIN.signature(a) for g, a in zip(truth.sources, anchor.world.plan[3:], strict=True))
        states[response] = (*scores, copy)
        for arm, after, score in zip(VARIANTS, answers[1:], scores[1:], strict=True):
            if after != answers[0]:
                key = arm, answers[0], after, scores[0], score
                writes[key] += .25*int(response in alphabet)/len(alphabet)+.75*int(response == factual)
    if states.keys() != alphabet | {factual}:
        raise ValueError('Incomplete frozen response law')
    points = .75*np.asarray(states[factual])+.25*np.mean([states[x] for x in sorted(alphabet)], axis=0)
    return {'read': paid, 'base': points[[0, 3]].tolist(), **{m: points[[i, 3]].tolist() for i, m in enumerate(VARIANTS, 1)},
            'factual': states[factual], 'writes': [{'method': m, 'before': a, 'after': b, 'old': x, 'new': y, 'mass': mass}
                                                  for (m, a, b, x, y), mass in sorted(writes.items())]}


def score(rows, family):
    observed = np.asarray([[r['variants'][m]['candidate'] for m in VARIANTS] for r in rows])
    controls = np.asarray([[[r['variants'][m]['controls'][n] for n in CONTROLS] for m in VARIANTS] for r in rows])
    delta = observed[:, :, None, :] - controls
    delta[abs(delta) < EPS] = 0.
    bands = intervals(rows, delta.reshape(len(rows), -1, 2), family).transpose(1, 2, 0)
    bands = bands.reshape(len(VARIANTS), len(CONTROLS), 2, 3)
    denominator = [len(rows), sum(r['endpoints'] for r in rows)]
    return {m: {'accuracy_pct': (100.*observed[:, i].sum(axis=0)/denominator).tolist(),
                'delta_pp': dict(zip(CONTROLS, bands[i].tolist(), strict=True)),
                'fixes': int(np.sum(delta[:, i, 0, 0] > EPS)), 'regressions': int(np.sum(delta[:, i, 0, 0] < -EPS))}
            for i, m in enumerate(VARIANTS)}


def run(paths):
    for name, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                      'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                      'training': 'edit_closure_venue_crossfit_20261124/development.json',
                      'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, name, RUN.BASE/rel)
    models = COMBO.replay.load(paths)
    parser, _, _, frozen, reader = models.fitted[:5]
    extractor = models.route[0]
    vocab = previous.method.normalized_names(extractor)
    read = RUN.intake.read
    baseline = read(BASE/'development.json')
    if (baseline['freeze'] != sha(BASE/'freeze.json') or read(BASE/'freeze.json')['implementation'] != sha(previous.method.__file__)
            or parser['weight_sha'] != read(BASE/'freeze.json')['mpnet']):
        raise ValueError('The parent venue decoder or its frozen MPNet changed')
    receipts = {r['key']: r for r in joblib.load(paths.reference)['rows']['train']}
    for _, _, native, frames in JOIN.old.partitions(paths, 'train', parser, frozen, reader['vectorizer']):
        raw = {d['dialogue_id']: d for d in native}
        if len(receipts) != 1834 or {(f.case.dialogue, f.case.turn) for f in frames} != receipts.keys():
            raise ValueError('The original training frames changed')
        model, counts = fill.relations.fit(receipts, raw, extractor)
    counts['eligible_by_label'] = {str(key): value for key, value in counts['eligible_by_label'].items()}
    if counts != read(paths.joint)['counts']:
        raise ValueError('The frozen relative classifier training supervision changed')
    paths.output.mkdir()
    package, lock = paths.output/'relative.joblib', paths.output/'freeze.json'
    joblib.dump(model, package)
    atomic_json(lock, {'source': sha(fill.__file__), 'driver': sha(__file__), 'training': counts, 'model': sha(package),
                       'reader': sha(fill.relations.__file__), 'parent_reader': sha(previous.method.__file__),
                       'reference': sha(paths.reference), 'parent': sha(BASE/'development.json'), 'mpnet': parser['weight_sha'],
                       'confidence': fill.MIN_CONFIDENCE, 'read_budget': 1, 'noise': .25})
    print('relative training', counts, flush=True)
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    dev = read(previous.prior.joint.DEV)
    family = baseline['family'] + 2*len(dev['groups'])*len(VARIANTS)*len(CONTROLS)
    groups = {}
    for _, section, native, frames in JOIN.old.partitions(paths, 'val', parser, frozen, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in native}
        remaining = {tuple(r['key']): r for r in baseline['groups'][section]['records']}
        originals = {tuple(r['key']): r for r in dev['groups'][section]['records']}
        rows = []
        for frame in frames:
            d, t = frame.case.dialogue, frame.case.turn
            old, original = remaining.pop((d, t)), originals.pop((d, t))
            prefix = JOIN.visible_prefix(by_id[d], t)
            forecasts = fill.public_requests(prefix, extractor, model)
            launched = {}
            read_ids = {m: original['choices'][m] for m in previous.READERS}
            prior = {'guarded_copy': old['candidate'], 'ec2': old['controls']['ec2_scoped'], 'mi': old['controls']['mi_scoped']}
            if [list(a) for a in frame.case.fields] != original['legal'] or old['read'] != original['legal'][read_ids['guarded_copy']]:
                raise ValueError('The original addresses changed')
            if forecasts:
                legacy = fill.relations.grounded_choices(prefix, extractor, fill.relations.choices(
                    forecasts, t, fill.MIN_CONFIDENCE, True))[-1]
                scope = previous.evidence(prefix, frame.case.fields, models)
                context = COMBO.context(COMBO.replay.public_plan.public_frame(frame), prefix, section, models)
                messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                for addr in sorted(set(read_ids.values())):
                    launched[addr] = replay(frame, prefix, section, messages, addr, context, models, scope, vocab, forecasts, legacy)
            variants = {}
            for m in VARIANTS:
                result = {}
                for n, addr in read_ids.items():
                    record = launched.get(addr)
                    if record is not None:
                        np.testing.assert_allclose(record['base'], prior[n], rtol=0., atol=EPS)
                    result[n] = record[m] if record is not None else prior[n]
                controls = {n: old['controls'][n] for n in CONTROLS if n not in ('previous', 'ec2_shared', 'mi_shared')}
                controls.update(previous=prior['guarded_copy'], ec2_shared=result['ec2'], mi_shared=result['mi'])
                variants[m] = {'candidate': result['guarded_copy'], 'controls': controls}
            rows.append({'key': [d, t], 'endpoints': old['endpoints'], 'read': old['read'], 'forecasts': forecasts,
                         'variants': variants, 'replays': launched})
        if remaining or originals:
            raise ValueError('The original development cohort changed')
        summary = score(rows, family)
        print(section, {m: (v['accuracy_pct'], v['fixes'], v['regressions']) for m, v in summary.items()}, flush=True)
        groups[section] = {'summary': summary, 'records': rows}
    atomic_json(paths.output/'development.json', {'stage': 'relative_slots_development', 'freeze': sha(lock),
                                                 'family': family, 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    run(cli.parse_args())
