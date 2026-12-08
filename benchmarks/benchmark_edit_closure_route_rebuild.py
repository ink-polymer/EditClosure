"""Materialize the frozen one-read route inputs before scoring a replay candidate."""

import joblib
import numpy as np

from . import benchmark_edit_closure_paid_consensus_replay as frozen


join, old, upstream, raw_replay = frozen.join, frozen.old, frozen.upstream, frozen.raw_replay


def scored_cohorts(paths, history, labels, score):
    parser, earlier, _, base = join.expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    models, receipts = upstream.fit(paths, parser, joblib.load(paths.venues))
    if raw_replay.verify_development(paths, models, receipts) != 356:
        raise ValueError('The raw pipeline no longer reproduces the upstream development ledger')
    print('Reproduced the 356 raw development frames', flush=True)
    spans, correction, opened, guard = map(joblib.load, (paths.spans, paths.prior, paths.open_model, paths.guard))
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
            if archived['sources'] != list(case.sources) or archived['reference'] != [sorted(v) for v in case.reference]:
                raise ValueError(f'Historical labels changed at {key}')
            fields = case.fields
            anchors = {name: fields.index(q) for name, q in join.other_queries(frame.rank).items()}
            features = [old.complete.features(frame, q, parser, earlier, decoder, metadata) for q in fields]
            selected = base['select'].choose(features, anchors)
            paid = fields[selected]
            if list(paid) != baseline['read'] or baseline['read'] != archived['read']:
                raise ValueError(f'The selected historical field changed at {key}')
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            predicted = join.predict_spans(spans, prefix)
            hints = join.field_text_hints(prefix, fields, predicted)
            typed = join.score(models[0], models[1], prefix)
            inputs = np.column_stack((join.query_features(frame, fields, predicted, hints, metadata),
                                      features, base['select'].scores(features)))
            update = join.OpenUpdate(join.StateCorrection(frame, paid, parser, earlier, decoder, join.SUPPORT, metadata),
                                     correction, predicted, hints)
            joined = join.record(frame, update, opened, guard, paid, inputs[selected], typed, predicted, section)
            unchanged = np.sum([join.values(s, (0,) * 5, case.sources) for s in joined.scenarios], axis=0)
            np.testing.assert_allclose(unchanged, baseline['controls']['robust_frozen'], atol=1e-12, rtol=0.)
            view = raw_replay.bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': selected}}, models)
            rows.append(score(view, baseline))
        counts = len(rows), len({r['key'][0] for r in rows})
        if older or targets or counts != frozen.prior.COHORTS[group]:
            raise ValueError(f'Historical roster changed for {group}')
        groups[group] = rows
        print('Rebuilt', group, len(rows), 'historical frames', flush=True)
    if groups.keys() != frozen.prior.COHORTS.keys():
        raise ValueError('A historical cohort is missing')
    return groups
