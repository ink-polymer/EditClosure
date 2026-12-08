"""Replay a development-frozen route decoder on the previously reported cohorts."""

from argparse import ArgumentParser
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_names as candidate
from . import benchmark_edit_closure_route_replay as previous


join, old = previous.join, previous.old
METHOD = 'grounded_venue'
CONTROLS = (*previous.CONTROLS, 'previous_route')


def bundle(frame, sources, prefix, receipt, models):
    branches = tuple(previous.closed_branches(frame, prefix, receipt, *models))
    return sources, prefix, receipt['fields'], branches


def verify_development(paths, models, saved):
    dev, frozen = map(previous.read_json, (paths.development, paths.candidate))
    if (frozen['stage'] != 'development' or frozen['parent'] != sha(paths.development)
            or frozen['implementation'] != sha(candidate.names.__file__) or frozen['source'] != sha(candidate.__file__)
            or tuple(frozen['method']) != candidate.names.ARMS or frozen['method'][-1] != METHOD):
        raise ValueError('The new route candidate differs from its archived development run')
    expected = previous.index(frozen['records'], lambda r: tuple(r['key']))
    older = previous.index(dev['records'], lambda r: tuple(r['key']))
    receipts = previous.index(saved, lambda r: r['key'])
    raw = {d['dialogue_id']: d for d in (*old.read_split(paths.data, 'val')[0], *old.masked_development(paths.data)[0])}
    for frame, sources in join.compile_rows(paths):
        key, turn = frame.key
        prefix = join.visible_prefix(raw[key], turn)
        result = candidate.score(bundle(frame, sources, prefix, receipts.pop(frame.key), models), older.pop(frame.key))
        if json.loads(json.dumps(result)) != expected.pop(frame.key):
            raise ValueError(f'Rebuilding from raw development input changed {frame.key}')
    if expected or older or receipts or len(frozen['records']) != 356:
        raise ValueError('The development roster changed')
    return len(frozen['records'])


def replay(paths, parser, earlier, base, lexical, models):
    archive = previous.read_json(paths.archive)
    if archive['stage'] != 'historical_diagnostic' or archive['method'] != previous.METHOD:
        raise ValueError('Expected the previously audited historical route run')
    spans, correction, opened, guard = map(joblib.load, (paths.spans, paths.prior, paths.open_model, paths.guard))
    groups = {}
    for group, section, raw, frames in old.partitions(paths, 'test', parser, base, lexical):
        dialogues = {d['dialogue_id']: d for d in raw}
        expected = previous.index(archive['records'][group], lambda r: tuple(r['key']))
        metadata = section == 'metadata'
        decoder = base['configuration'][section]['decoder']
        rows = []
        for frame in frames:
            case = frame.case
            key = case.dialogue, case.turn
            archived = expected.pop(key)
            past = archived['route']
            fields = case.fields
            if (section != past['section'] or archived['endpoints'] != sum(s >= 0 for s in case.sources)
                    or archived['sources'] != list(case.sources) or archived['reference'] != [sorted(v) for v in case.reference]
                    or tuple(archived['read']) not in fields or set(archived['controls']) != set(previous.CONTROLS)):
                raise ValueError(f'The historical inputs or controls changed for {key}')
            anchors = {m: fields.index(q) for m, q in join.other_queries(frame.rank).items()}
            features = [old.complete.features(frame, q, parser, earlier, decoder, metadata) for q in fields]
            selected = base['select'].choose(features, anchors)
            paid = fields[selected]
            if list(paid) != archived['read'] or paid[1] >= case.turn:
                raise ValueError(f'The original single read changed at {key}')
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            predicted = join.predict_spans(spans, prefix)
            hints = join.field_text_hints(prefix, fields, predicted)
            typed = join.score(models[0], models[1], prefix)
            inputs = np.column_stack((join.query_features(frame, fields, predicted, hints, metadata),
                                      features, base['select'].scores(features)))
            update = join.OpenUpdate(join.StateCorrection(frame, paid, parser, earlier, decoder, join.SUPPORT, metadata),
                                     correction, predicted, hints)
            joined = join.record(frame, update, opened, guard, paid, inputs[selected], typed, predicted, section)
            initial = np.sum([join.values(s, (0,)*5, case.sources) for s in joined.scenarios], axis=0)
            np.testing.assert_allclose(initial, archived['controls']['robust_frozen'], rtol=0., atol=1e-12, err_msg=str(key))
            view = bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': selected}}, models)
            result = candidate.score(view, past)
            if (result['parent'] != archived['candidate'] or result['clean'][0][0] != past['clean']['accuracy'][0]):
                raise ValueError(f'The comparison with the previous route decoder changed at {key}')
            rows.append({'key': key, 'read': paid, 'endpoints': archived['endpoints'], 'reference': archived['reference'],
                         'sources': case.sources, 'candidate': result['scores'][-1],
                         'controls': {**archived['controls'], 'previous_route': archived['candidate']},
                         'prior_clean_state': past['clean']['accuracy'][-1], 'new_clean_state': result['clean'][-1][0],
                         'pre_route_clean_state': past['clean']['accuracy'][0], 'route': result})
        if expected:
            raise ValueError(f'Omitted historical frames from {group}')
        groups[group] = rows
        print('Rebuilt raw frames and matched archived controls:', group, len(rows), flush=True)
    if groups.keys() != archive['records'].keys():
        raise ValueError('The historical cohort roster changed')
    return groups


def summarize(groups):
    family = 2 * len(groups) * len(CONTROLS)
    results = {}
    for group, rows in groups.items():
        end = np.asarray([r['candidate'] for r in rows])
        baseline = np.asarray([[r['controls'][m] for m in CONTROLS] for r in rows])
        denominator = np.asarray((len(rows), sum(r['endpoints'] for r in rows)))
        delta = end[:, None, :] - baseline
        delta[np.abs(delta) < 1e-12] = 0.
        bounds = candidate.old.intervals(rows, delta, family)
        regressions = [r for r in rows if r['pre_route_clean_state'] > r['prior_clean_state']]
        results[group] = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': int(denominator[1]),
                          'candidate_percent': (100 * end.sum(axis=0) / denominator).tolist(),
                          'known_regression_frames_fixed': [r['key'] for r in regressions if r['new_clean_state']],
                          'known_regression_frames_remaining': [r['key'] for r in regressions if not r['new_clean_state']],
                          'new_clean_fixes': [r['key'] for r in rows if r['new_clean_state'] > r['prior_clean_state']],
                          'new_clean_regressions': [r['key'] for r in rows if r['new_clean_state'] < r['prior_clean_state']],
                          'controls': {m: {'percent': (100 * baseline[:, i].sum(axis=0) / denominator).tolist(),
                                           'difference_lo_hi_pp': bounds[:, i].T.tolist()} for i, m in enumerate(CONTROLS)}}
        result = results[group]
        print(group, result['candidate_percent'], 'vs previous', result['controls']['previous_route']['difference_lo_hi_pp'],
              'known fixes', len(result['known_regression_frames_fixed']), '/', len(regressions),
              'new clean regressions', len(result['new_clean_regressions']), flush=True)
    return family, results


def run(paths):
    paths.output.mkdir(parents=True)
    parser, earlier, _, base = join.expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    models, receipts = previous.fit(paths, parser, joblib.load(paths.venues))
    verified = verify_development(paths, models, receipts)
    identity = {k: sha(getattr(paths, k)) for k in ('reader', 'spans', 'prior', 'open_model', 'guard', 'venues', 'reference',
                                                   'training', 'joint', 'development', 'candidate', 'archive')}
    atomic_json(paths.output/'freeze.json', {'method': METHOD, 'implementation': sha(candidate.names.__file__),
                                            'candidate_scorer': sha(candidate.__file__), 'replay': sha(__file__),
                                            'matched_development_frames': verified, 'identity': identity})
    print('Reproduced all', verified, 'frozen development frames before historical scoring', flush=True)
    rows = replay(paths, parser, earlier, base, lexical, models)
    family, results = summarize(rows)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'method': METHOD,
                  'freeze': sha(paths.output/'freeze.json'), 'family_size': family, 'results': results, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model',
                 'guard', 'venues', 'reference', 'training', 'joint', 'development', 'candidate', 'archive', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
