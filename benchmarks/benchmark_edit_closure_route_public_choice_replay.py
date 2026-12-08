"""Rebuild the frozen public-choice rule on previously scored route cohorts."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_observation_guard as protected
from . import benchmark_edit_closure_route_public_choice as experiment


join, old, upstream, raw_replay = protected.join, protected.old, protected.upstream, protected.raw_replay
PRIMARY = 'source_preserving'
CONTROLS = ('previous_protection', 'prior', *raw_replay.CONTROLS)
COHORTS = {'crosswoz_test': (183, 69), 'dstc9_public': (100, 35), 'metadata_taxi': (76, 37)}
ARTIFACTS = ('reader', 'prior', 'spans', 'open_model', 'guard', 'venues', 'reference', 'training', 'joint',
             'development', 'candidate', 'archive', 'protected_archive', 'ready')
CONTRASTS = [(PRIMARY, name) for name in CONTROLS] + [
    (arm, CONTROLS[0]) for arm in experiment.choice.ARMS if arm != PRIMARY
]


def rebuild(paths, protected_archive, names_archive):
    parser, earlier, _, base = join.expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    models, receipts = upstream.fit(paths, parser, joblib.load(paths.venues))
    verified = raw_replay.verify_development(paths, models, receipts)
    if verified != 356:
        raise ValueError('The frozen raw pipeline did not reproduce the 356 development frames')
    print(f'Reproduced {verified} raw development frames', flush=True)
    spans, correction, opened, guard = map(joblib.load, (paths.spans, paths.prior, paths.open_model, paths.guard))
    groups = {}
    for group, section, raw, frames in old.partitions(paths, 'test', parser, base, lexical):
        dialogues = {d['dialogue_id']: d for d in raw}
        priors = upstream.index(protected_archive['records'][group], lambda r: tuple(r['key']))
        labels = upstream.index(names_archive['records'][group], lambda r: tuple(r['key']))
        decoder = base['configuration'][section]['decoder']
        metadata = section == 'metadata'
        rows = []
        for frame in frames:
            case = frame.case
            key = case.dialogue, case.turn
            prior, archived = priors.pop(key), labels.pop(key)
            if (prior['section'] != section or archived['sources'] != list(case.sources)
                    or archived['reference'] != [sorted(v) for v in case.reference]
                    or set(prior['controls']) != set(CONTROLS[1:])):
                raise ValueError(f'The held data or control roster changed at {key}')
            fields = case.fields
            anchors = {m: fields.index(q) for m, q in join.other_queries(frame.rank).items()}
            links = [old.complete.features(frame, q, parser, earlier, decoder, metadata) for q in fields]
            j = base['select'].choose(links, anchors)
            paid = fields[j]
            if list(paid) != prior['read'] or prior['read'] != archived['read']:
                raise ValueError(f'The original selected read changed at {key}')
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            predicted = join.predict_spans(spans, prefix)
            hints = join.field_text_hints(prefix, fields, predicted)
            typed = join.score(models[0], models[1], prefix)
            inputs = np.column_stack((join.query_features(frame, fields, predicted, hints, metadata),
                                      links, base['select'].scores(links)))
            update = join.OpenUpdate(join.StateCorrection(frame, paid, parser, earlier, decoder, join.SUPPORT, metadata),
                                     correction, predicted, hints)
            joined = join.record(frame, update, opened, guard, paid, inputs[j], typed, predicted, section)
            original = np.sum([join.values(s, (0,) * 5, case.sources) for s in joined.scenarios], axis=0)
            np.testing.assert_allclose(original, prior['controls']['robust_frozen'], atol=1e-12, rtol=0.)
            view = raw_replay.bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': j}}, models)
            row = experiment.score(view, prior)
            row['controls'] = {CONTROLS[0]: prior['scores'][-1], **prior['controls']}
            rows.append(row)
        observed = len(rows), len({r['key'][0] for r in rows})
        if priors or labels or observed != COHORTS[group]:
            raise ValueError(f'Incomplete historical coverage of {group}')
        groups[group] = rows
        print(f'Rebuilt {group}: {observed[0]} historical frames', flush=True)
    if groups.keys() != COHORTS.keys():
        raise ValueError('The historical cohort roster changed')
    return groups


def summarize(groups):
    family = 2 * len(COHORTS) * len(CONTRASTS)
    report = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'] for r in rows])
        controls = np.asarray([[r['controls'][name] for name in CONTROLS] for r in rows])
        clean = np.asarray([r['clean'] for r in rows])
        denom = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        diffs = np.stack([scores[:, experiment.METHODS.index(a)] - controls[:, CONTROLS.index(b)]
                          for a, b in CONTRASTS], axis=1)
        diffs[np.abs(diffs) < 1e-12] = 0.
        bands = protected.previous.old.intervals(rows, diffs, family)
        methods = {}
        for i, name in enumerate(experiment.choice.ARMS, 1):
            result = {'percent': (100. * scores[:, i].sum(axis=0) / denom).tolist(),
                      'contrasts': {b: bands[:, j].T.tolist() for j, (a, b) in enumerate(CONTRASTS) if a == name},
                      'clean_fixes': [r['key'] for r, before, after in zip(rows, clean[:, 0, 0], clean[:, i, 0], strict=True)
                                      if after > before],
                      'clean_regressions': [r['key'] for r, before, after in zip(rows, clean[:, 0, 0], clean[:, i, 0], strict=True)
                                            if after < before]}
            methods[name] = result
            print(group, name, result['percent'], result['contrasts'][CONTROLS[0]],
                  len(result['clean_fixes']), len(result['clean_regressions']), flush=True)
        report[group] = {'frames': len(rows), 'dialogues': COHORTS[group][1], 'endpoints': int(denom[1]), 'methods': methods,
                         'control_percent': dict(zip(CONTROLS, (100. * controls.sum(axis=0) / denom).tolist(), strict=True))}
    return family, report


def run(paths):
    ready = upstream.read_json(paths.ready)
    checkpoint = paths.protected_archive.with_name('freeze.json')
    if (ready['stage'] != 'development' or ready['methods'] != list(experiment.METHODS)
            or ready['source'] != sha(experiment.__file__) or ready['implementation'] != sha(experiment.choice.__file__)
            or ready['parent'] != upstream.read_json(checkpoint)['development']
            or sum(r['frames'] for r in ready['results'].values()) != 356):
        raise ValueError('Expected the locked public-choice development candidate')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'implementation': ready['implementation'], 'primary': PRIMARY,
                         'methods': experiment.METHODS, 'contrasts': CONTRASTS, 'cohorts': COHORTS,
                         'inputs': {key: sha(getattr(paths, key)) for key in ARTIFACTS}})
    guarded, names = map(upstream.read_json, (paths.protected_archive, paths.archive))
    if (guarded['stage'] != 'historical_diagnostic' or names['stage'] != 'historical_diagnostic'
            or guarded['methods'] != list(protected.METHODS) or names['method'] != raw_replay.METHOD
            or guarded['freeze'] != sha(checkpoint) or names['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('The previously scored historical inputs could not be verified')
    groups = rebuild(paths, guarded, names)
    family, report = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                 'primary': PRIMARY, 'family': family, 'methods': experiment.METHODS, 'results': report, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
