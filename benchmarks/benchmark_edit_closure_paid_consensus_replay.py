"""Replay the frozen paid consensus on the three already scored route cohorts."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_paid_consensus as candidate
from . import benchmark_edit_closure_route_public_choice_replay as prior


join, old, upstream, raw_replay = prior.join, prior.old, prior.upstream, prior.raw_replay
PRIMARY = 'route_agreement'
CONTROLS = ('source_preserving', *prior.CONTROLS)
ARTIFACTS = tuple(k for k in prior.ARTIFACTS if k not in ('protected_archive', 'ready')) + ('prior_history', 'ready')
CONTRASTS = [(PRIMARY, control) for control in CONTROLS] + [(arm, CONTROLS[0]) for arm in candidate.METHODS[2:]]


def replay(paths, history, labels):
    parser, earlier, _, base = join.expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    models, receipts = upstream.fit(paths, parser, joblib.load(paths.venues))
    if raw_replay.verify_development(paths, models, receipts) != 356:
        raise ValueError('The raw pipeline did not reproduce the locked upstream development ledger')
    print('Reproduced the 356 raw development frames', flush=True)
    spans, correction, opened, guard = map(joblib.load, (paths.spans, paths.prior, paths.open_model, paths.guard))
    vocab = parser['routes']['vocab']
    patterns = candidate.consensus.patterns(vocab)
    groups = {}
    for group, section, raw, frames in old.partitions(paths, 'test', parser, base, lexical):
        dialogues = {d['dialogue_id']: d for d in raw}
        older = upstream.index(history['records'][group], lambda r: tuple(r['key']))
        targets = upstream.index(labels['records'][group], lambda r: tuple(r['key']))
        decoder = base['configuration'][section]['decoder']
        metadata = section == 'metadata'
        rows = []
        for frame in frames:
            case = frame.case
            key = case.dialogue, case.turn
            baseline, archived = older.pop(key), targets.pop(key)
            if baseline['section'] != section or archived['sources'] != list(case.sources) or archived['reference'] != [
                sorted(v) for v in case.reference
            ] or set(baseline['controls']) != set(CONTROLS[1:]):
                raise ValueError(f'Historical labels or controls changed for {key}')
            fields = case.fields
            anchors = {m: fields.index(q) for m, q in join.other_queries(frame.rank).items()}
            features = [old.complete.features(frame, q, parser, earlier, decoder, metadata) for q in fields]
            picked = base['select'].choose(features, anchors)
            paid = fields[picked]
            if list(paid) != baseline['read'] or baseline['read'] != archived['read']:
                raise ValueError(f'The selected historical field changed for {key}')
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            predicted = join.predict_spans(spans, prefix)
            hints = join.field_text_hints(prefix, fields, predicted)
            typed = join.score(models[0], models[1], prefix)
            inputs = np.column_stack((join.query_features(frame, fields, predicted, hints, metadata),
                                      features, base['select'].scores(features)))
            update = join.OpenUpdate(join.StateCorrection(frame, paid, parser, earlier, decoder, join.SUPPORT, metadata),
                                     correction, predicted, hints)
            joined = join.record(frame, update, opened, guard, paid, inputs[picked], typed, predicted, section)
            unchanged = np.sum([join.values(s, (0,) * 5, case.sources) for s in joined.scenarios], axis=0)
            np.testing.assert_allclose(unchanged, baseline['controls']['robust_frozen'], atol=1e-12, rtol=0.)
            view = raw_replay.bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': picked}}, models)
            row = candidate.score(view, baseline, vocab, patterns)
            row['controls'] = {CONTROLS[0]: baseline['scores'][-1], **baseline['controls']}
            rows.append(row)
        if older or targets or (len(rows), len({r['key'][0] for r in rows})) != prior.COHORTS[group]:
            raise ValueError(f'The historical roster changed for {group}')
        groups[group] = rows
        print('Rebuilt', group, len(rows), 'historical frames', flush=True)
    if groups.keys() != prior.COHORTS.keys():
        raise ValueError('A historical cohort is missing')
    return groups


def summarize(groups):
    family = 2 * len(prior.COHORTS) * len(CONTRASTS)
    outcomes = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'] for r in rows])
        controls = np.asarray([[r['controls'][name] for name in CONTROLS] for r in rows])
        denom = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        deltas = np.stack([scores[:, candidate.METHODS.index(m)] - controls[:, CONTROLS.index(c)]
                           for m, c in CONTRASTS], axis=1)
        deltas[np.abs(deltas) < 1e-12] = 0.
        bands = candidate.current.upstream.previous.old.intervals(rows, deltas, family)
        methods = {}
        for i, method in enumerate(candidate.METHODS[1:], 1):
            result = {'percent': (100. * scores[:, i].sum(axis=0) / denom).tolist(),
                      'contrasts': {control: bands[:, j].T.tolist() for j, (m, control) in enumerate(CONTRASTS) if m == method},
                      'fix_dialogues': len({r['key'][0] for r in rows if r['fix_mass'][i] > 0.}),
                      'loss_dialogues': len({r['key'][0] for r in rows if r['loss_mass'][i] > 0.})}
            methods[method] = result
            print(group, method, result['percent'], result['contrasts'][CONTROLS[0]],
                  'fix/loss dialogues', result['fix_dialogues'], result['loss_dialogues'], flush=True)
        outcomes[group] = {'frames': len(rows), 'dialogues': prior.COHORTS[group][1], 'endpoints': int(denom[1]),
                           'methods': methods,
                           'control_percent': dict(zip(CONTROLS, (100. * controls.sum(axis=0) / denom).tolist(), strict=True))}
    return family, outcomes


def run(paths):
    ready = upstream.read_json(paths.ready)
    previous = upstream.read_json(paths.prior_history.with_name('freeze.json'))
    if (ready['stage'] != 'development' or ready['methods'] != list(candidate.METHODS)
            or ready['source'] != sha(candidate.__file__) or ready['implementation'] != sha(candidate.consensus.__file__)
            or ready['parser'] != sha(paths.artifact/'parser.joblib') or ready['frozen'] != previous['inputs']['ready']
            or sum(r['frames'] for r in ready['results'].values()) != 356):
        raise ValueError('Expected the locked new development candidate and original parser')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'implementation': ready['implementation'], 'primary': PRIMARY,
                         'methods': candidate.METHODS, 'contrasts': CONTRASTS, 'cohorts': prior.COHORTS,
                         'inputs': {key: sha(getattr(paths, key)) for key in ARTIFACTS}})
    history, labels = map(upstream.read_json, (paths.prior_history, paths.archive))
    if (history['stage'] != 'historical_diagnostic' or history['primary'] != prior.PRIMARY
            or history['freeze'] != sha(paths.prior_history.with_name('freeze.json'))
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Expected the matching previously scored cohorts')
    groups = replay(paths, history, labels)
    family, summary = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                 'methods': candidate.METHODS, 'primary': PRIMARY, 'family': family, 'results': summary, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
