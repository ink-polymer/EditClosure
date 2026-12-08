"""Replay fixed-budget route name guards on archived and freshly rebuilt branches."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_names as previous
from . import benchmark_edit_closure_route_names_replay as raw_replay
from . import edit_closure_route_observation_guard as guard


join, old, upstream = raw_replay.join, raw_replay.old, raw_replay.previous
METHODS = ('prior', *guard.METHODS)


def score(view, older, frozen):
    sources, prefix, fields, branches = view
    key = tuple(frozen['key'])
    paid = tuple(frozen['read'])
    if paid not in fields or paid[1] >= key[1] or prefix[-1][0] != key[1] or sum(s >= 0 for s in sources) != frozen['endpoints']:
        raise ValueError(f'Invalid read receipt for {key}')
    request = guard.names.route.normalized_route(prefix, key[1])
    addresses = guard.names.route.witnesses(request, prefix, fields, paid, key[1])
    scores = np.zeros((len(METHODS), 2))
    clean, edits = None, []
    before = np.zeros(2)
    for row, initial, evidence, proofs in branches:
        if row.field != paid or any(h not in fields or h == paid or h[1] >= key[1] for h in evidence):
            raise ValueError('A branch changed the original read information')
        base = previous.old.baseline.replan(row, initial, prefix, evidence, proofs)
        before += guard.names.public.values(row, base, sources)
        portions = list(guard.cases(row, base, request, addresses, prefix))
        if abs(sum(case.weight for case, *_ in portions) - row.weight) > 1e-12:
            raise ValueError('A name guard changed response probability')
        for case, *plans in portions:
            measured = np.asarray([p.score(case, sources) for p in plans])
            if abs(measured[1, 1] - measured[0, 1]) > 1e-12:
                raise ValueError('A display-only guard changed a COPY source')
            scores += measured
            if any(p != plans[0] for p in plans[1:]):
                for plan in plans:
                    if any(isinstance(b, tuple) and (b[1] >= key[1] or (b != a and b not in fields))
                           for a, b in zip(base.plan, plan.world.plan, strict=True)):
                        raise ValueError('A guard produced an unapproved source address')
                observations = [(v, guard.names.prior.paid.RATE / row.alphabet) for v in case.alternatives]
                if case.clean is not None:
                    observations.append((case.clean, 1. - guard.names.prior.paid.RATE))
                exact = sum(w * np.asarray([previous.observed_score(p, case, v, sources) for p in plans]) for v, w in observations)
                np.testing.assert_allclose(measured, exact, rtol=0., atol=1e-12)
                edits.append({'weight': case.weight, 'observations': len(observations), 'has_clean': case.clean is not None,
                              'against_prior': (measured[1:] - measured[0]).tolist()})
            if case.clean is not None:
                if clean is not None:
                    raise ValueError('The frame has more than one clean response')
                clean = [previous.observed_score(p, case, case.clean, sources) for p in plans]
    if clean is None:
        raise ValueError('Missing clean response')
    np.testing.assert_allclose(before, older['baseline'], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores[0], frozen['scores'][-1], atol=1e-12, rtol=0.)
    if list(clean[0]) != frozen['clean'][-1]:
        raise ValueError(f'The previous decoder changed at {key}')
    return {'key': key, 'read': paid, 'section': frozen['section'], 'endpoints': frozen['endpoints'],
            'scores': scores.tolist(), 'clean': clean, 'edits': edits}


def summarize(groups, controls):
    family = len(groups) * len(guard.METHODS) * len(controls) * 2
    results = {}
    for group, rows in groups.items():
        data = np.asarray([r['scores'] for r in rows])
        base = np.asarray([[r['controls'][c] for c in controls] for r in rows])
        den = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        delta = data[:, 1:, None, :] - base[:, None, :, :]
        delta[np.abs(delta) < 1e-12] = 0.
        grouped = delta.reshape(len(rows), -1, 2)
        intervals = previous.old.intervals(rows, grouped, family).reshape(3, len(guard.METHODS), len(controls), 2)
        clean = np.asarray([r['clean'] for r in rows])[:, :, 0]
        summaries = {}
        for i, name in enumerate(guard.METHODS, 1):
            values = {'percent': (100. * data[:, i].sum(axis=0) / den).tolist(),
                      'contrasts': {m: intervals[:, i - 1, j, :].T.tolist() for j, m in enumerate(controls)},
                      'clean_fixed': [r['key'] for r, hit in zip(rows, clean[:, i] > clean[:, 0], strict=True) if hit],
                      'clean_regressions': [r['key'] for r, hit in zip(rows, clean[:, i] < clean[:, 0], strict=True) if hit]}
            summaries[name] = values
            print(group, name, values['percent'], 'relative to prior', values['contrasts']['prior'],
                  'clean fixes/losses', len(values['clean_fixed']), len(values['clean_regressions']), flush=True)
        results[group] = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': int(den[1]),
                          'control_percent': dict(zip(controls, (100. * base.sum(axis=0) / den).tolist(), strict=True)),
                          'methods': summaries}
    return family, results


def development(paths):
    earlier = upstream.read_json(paths.development)
    frozen = upstream.read_json(paths.candidate)
    if (frozen['parent'] != sha(paths.development) or frozen['capture'] != sha(paths.capture)
            or frozen['source'] != sha(previous.__file__) or frozen['implementation'] != sha(previous.names.__file__)):
        raise ValueError('The previous route model or development data changed')
    branches = joblib.load(paths.capture)['frames']
    earlier = upstream.index(earlier['records'], lambda r: tuple(r['key']))
    by_group = defaultdict(list)
    for frozen_row in frozen['records']:
        key = tuple(frozen_row['key'])
        row = score(branches.pop(key), earlier.pop(key), frozen_row)
        row['controls'] = {'prior': frozen_row['scores'][-1], 'protected_route': frozen_row['parent']}
        by_group[row['section']].append(row)
    if branches or earlier or sum(len(v) for v in by_group.values()) != 356:
        raise ValueError('Changed the 356-frame development roster')
    return by_group


def rebuilt(paths):
    parser, earlier, _, base = join.expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    models, receipts = upstream.fit(paths, parser, joblib.load(paths.venues))
    verified = raw_replay.verify_development(paths, models, receipts)
    if verified != 356:
        raise ValueError('The raw checkpoint did not reproduce the development decoder')
    print('Reproduced all', verified, 'raw development frames', flush=True)
    archive = upstream.read_json(paths.archive)
    if (archive['stage'] != 'historical_diagnostic' or archive['method'] != raw_replay.METHOD
            or archive['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Expected the verified prior historical replay')
    spans, correction, opened, old_guard = map(joblib.load, (paths.spans, paths.prior, paths.open_model, paths.guard))
    groups = {}
    for group, section, raw, frames in old.partitions(paths, 'test', parser, base, lexical):
        dialogues = {d['dialogue_id']: d for d in raw}
        expected = upstream.index(archive['records'][group], lambda r: tuple(r['key']))
        decoder = base['configuration'][section]['decoder']
        metadata = section == 'metadata'
        rows = []
        for frame in frames:
            case = frame.case
            key = case.dialogue, case.turn
            archived = expected.pop(key)
            saved = archived['route']
            if (saved['section'] != section or archived['sources'] != list(case.sources)
                    or archived['reference'] != [sorted(v) for v in case.reference] or set(archived['controls']) != set(raw_replay.CONTROLS)):
                raise ValueError(f'Historical labels or controls changed at {key}')
            fields = case.fields
            anchors = {m: fields.index(q) for m, q in join.other_queries(frame.rank).items()}
            features = [old.complete.features(frame, q, parser, earlier, decoder, metadata) for q in fields]
            j = base['select'].choose(features, anchors)
            paid = fields[j]
            if list(paid) != archived['read']:
                raise ValueError(f'The original read address changed at {key}')
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            predicted = join.predict_spans(spans, prefix)
            hints = join.field_text_hints(prefix, fields, predicted)
            typed = join.score(models[0], models[1], prefix)
            inputs = np.column_stack((join.query_features(frame, fields, predicted, hints, metadata),
                                      features, base['select'].scores(features)))
            update = join.OpenUpdate(join.StateCorrection(frame, paid, parser, earlier, decoder, join.SUPPORT, metadata),
                                     correction, predicted, hints)
            joined = join.record(frame, update, opened, old_guard, paid, inputs[j], typed, predicted, section)
            check = np.sum([join.values(s, (0,)*5, case.sources) for s in joined.scenarios], axis=0)
            np.testing.assert_allclose(check, archived['controls']['robust_frozen'], atol=1e-12, rtol=0.)
            view = raw_replay.bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': j}}, models)
            row = score(view, {'baseline': archived['controls']['joint_alias']}, saved)
            row['controls'] = {'prior': archived['candidate'], **archived['controls']}
            rows.append(row)
        if expected:
            raise ValueError(f'Incomplete historical coverage of {group}')
        groups[group] = rows
        print('Rebuilt', group, len(rows), 'historical frames', flush=True)
    if groups.keys() != archive['records'].keys():
        raise ValueError('The historical cohort roster changed')
    return groups


def run(paths):
    paths.output.mkdir(parents=True)
    groups = development(paths)
    family, outcomes = summarize(groups, ('prior', 'protected_route'))
    atomic_json(paths.output/'development.json', {'source': sha(__file__), 'implementation': sha(guard.__file__),
                 'stage': 'development', 'family': family, 'methods': METHODS, 'results': outcomes, 'records': groups})
    if not paths.historical:
        return
    inputs = {k: sha(getattr(paths, k)) for k in ('reader', 'spans', 'prior', 'open_model', 'guard', 'venues', 'reference',
                                                 'training', 'joint', 'development', 'candidate', 'archive')}
    atomic_json(paths.output/'freeze.json', {'source': sha(__file__), 'implementation': sha(guard.__file__),
                 'development': sha(paths.output/'development.json'), 'methods': METHODS, 'inputs': inputs})
    groups = rebuilt(paths)
    family, outcomes = summarize(groups, ('prior', *raw_replay.CONTROLS))
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(paths.output/'freeze.json'),
                 'family': family, 'methods': METHODS, 'results': outcomes, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--historical', action='store_true')
    for name in ('development', 'candidate', 'capture', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    more = ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model',
            'guard', 'venues', 'reference', 'training', 'joint', 'archive')
    for name in more:
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path)
    args = cli.parse_args()
    if args.historical and any(getattr(args, key) is None for key in more):
        cli.error('Raw historical replay needs all model artifacts and input locations')
    run(args)
