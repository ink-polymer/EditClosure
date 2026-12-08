"""Extract public robustness features for the frozen English decoder."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_read_stability as stability
from benchmarks.results.edit_closure_blind_intake_20261126 import english_read_value as replay
from benchmarks.results.edit_closure_public_plan_20261126 import replay as public_plan
from experiments.io import atomic_json, sha


RUN = replay.previous
JOIN = RUN.JOIN


def proposals(prefix, fields, messages, models):
    turn = prefix[-1][0]
    stamps = RUN.ROUTE.past_tags(messages, turn)
    tagged = RUN.ROUTE.tagged_route(prefix, turn, stamps)
    request = RUN.ROUTE.selected_route(prefix, RUN.TRANSPORT.choice.names.route.normalized_route(prefix, turn), tagged)
    intent = RUN.TRANSPORT.intent.analyze(prefix, station_queries=True, require_reply=True)
    if not stamps and intent.transit is not None and not intent.explicit_taxi:
        request = None
    names = []
    extractor = models.route[0]
    for paid in fields:
        lines, options, _, normalized = public_plan.lexical.claim(prefix, fields, paid, extractor)
        _, _, proposed = public_plan.policy.nominate(paid, request, fields, prefix, lines, options, normalized,
                                                    extractor.venue_counts[paid[0]])
        names.append(proposed)
    return names


def frame_features(frame, prefix, section, messages, expected, models):
    public = public_plan.public_frame(frame)
    case = public.case
    key = case.dialogue, case.turn
    fields = case.fields
    if [list(q) for q in fields] != expected['fields']:
        raise ValueError(f'The public read menu changed at {key}')
    parser, old, _, base, _, span_model, *_ = models.fitted
    metadata = section == 'metadata'
    decoder = base['configuration'][section]['decoder']
    spans = JOIN.predict_spans(span_model, prefix)
    hints = JOIN.field_text_hints(prefix, fields, spans)
    typed = JOIN.score(*models.route[:2], prefix)
    original = [RUN.trippy.complete.features(public, q, parser, old, decoder, metadata) for q in fields]
    choices = {m: fields.index(q) for m, q in JOIN.other_queries(public.rank).items()}
    paid = base['select'].choose(original, choices)
    if paid != expected['selected']['frozen']:
        raise ValueError(f'The frozen address changed at {key}')
    inputs = np.column_stack((JOIN.query_features(public, fields, spans, hints, metadata), original,
                              base['select'].scores(original)))
    nominated = proposals(prefix, fields, messages, models)
    laws = []
    for i, (address, name) in enumerate(zip(fields, nominated, strict=True)):
        alphabet, lexical = case.priors[address]
        placeholder = name if name is not None else alphabet[int(lexical.argmax())]
        simulation = replay.add_label(public, address, placeholder)
        read, predicted = replay.table(simulation, key, prefix, messages, i, inputs, spans, hints, typed, section, models)
        if tuple(read.names) != tuple(alphabet):
            raise ValueError('The simulated response alphabet changed')
        laws.append(stability.response_laws(predicted, alphabet, lexical, nominated=name))
    return {'key': key, 'fields': fields, 'frozen': paid, 'witnessed': [name is not None for name in nominated],
            'stability': stability.features(laws, fields, paid, [name is not None for name in nominated]).tolist()}


def run(paths):
    models = replay.load(paths)
    source = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    archive = RUN.intake.read(paths.address_scores)
    if archive['stage'] != 'development_diagnostic' or archive['archive'] != sha(replay.ROOT/'route-development.json'):
        raise ValueError('Expected the original development address experiment')
    pending = {tuple(r['key']): r for g in archive['groups'].values() for r in g['records']}
    parser, _, _, selector, reader = models.fitted[:5]
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        public = {d['dialogue_id']: d for d in raw}
        rows = []
        for i, frame in enumerate(frames, 1):
            case = frame.case
            key = case.dialogue, case.turn
            prefix = JOIN.visible_prefix(public[key[0]], key[1])
            messages = source[key[0].split(':', 1)[1]]['messages'][:key[1]] if section == 'metadata' else ()
            rows.append(frame_features(frame, prefix, section, messages, pending.pop(key), models))
            if i % 50 == 0 or i == len(frames):
                print(section, i, '/', len(frames), 'public response tables', flush=True)
        groups[section] = rows
    if pending:
        raise ValueError('Missing original development frames')
    atomic_json(paths.output, {'stage': 'pre_read_development_features', 'read_budget': 1, 'source': sha(__file__),
                               'policy': sha(stability.__file__), 'address_scores': sha(paths.address_scores), 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'address-scores', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
