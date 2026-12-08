"""Produce native five-slot response traces with the original frozen MPNet reader."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import joblib
import numpy as np

from experiments.io import sha
from . import benchmark_edit_closure_postread_source as post
from . import benchmark_edit_closure_postread_source_replay as frozen
from . import benchmark_edit_closure_trippy as trippy
from . import edit_closure_fresh_english_controls as selectors
from .edit_closure_alias_bindings import AliasedWorld
from . import edit_closure_holdout_intake as intake
from .edit_closure_crosswoz import to_dialogue
from .edit_closure_multiwoz_reader import MODEL_REVISION, raw_text
from .edit_closure_open_replan import materialize
from .edit_closure_source_cohort import past_taxi_prefixes
from .results.edit_closure_replan_guard_20261126 import replay as shared


BASE = trippy.paper.BASE
PARENT = trippy.paper.PARENT
ROUTE = frozen.previous.route
JOIN = trippy.join
TRANSPORT = post.trial
RAW = frozen.previous.rebuild.raw_replay
GROUPS = {'crosswoz_test': 'crosswoz-en', 'dstc9_public': 'dstc9-crosswoz-en', 'metadata_taxi': 'crosswoz-en-unused'}
STAGE = 'fresh_dialogue_iid25'
MODES = ('original', 'venue_relative')
UPDATED_CONTROLS = ('original_frozen', 'shared_decoder_ec2', 'shared_decoder_mi')
LATE = ('candidate', 'protected_baseline', 'text_shared_write', 'act_shared_write',
        'alias_conservation', 'legal_with_aliases', 'address_grounded')
EARLY = ('joint_alias', 'previous_route', 'prior', 'previous_protection', 'source_preserving',
         'route_agreement', 'spelling_guard')
ABLATIONS = ('fixed_plan', 'trippy_mpnet')
ARMS = (*LATE, *EARLY, *ABLATIONS, *selectors.COMPLETE, *selectors.ROBUST)


def identities(mode='original'):
    files = {name: BASE/path for name, path in trippy.paper.ARTIFACTS.items()}
    files['parser'] = BASE/'edit_closure_complete_20261124/parser.joblib'
    files['selector'] = BASE/'edit_closure_complete_20261124/frozen.joblib'
    files['trippy_heads'] = shared.PREVIOUS/'heads.joblib'
    files['trippy_lock'] = shared.PREVIOUS/'freeze.json'
    parent = intake.read(PARENT)
    digests = {n: sha(p) for n, p in files.items()}
    historical, heads = parent['inputs'], intake.read(files['trippy_lock'])
    if (parent['parser'] != digests['parser'] or sha(frozen.__file__) != parent['source']
            or parent['screen'] != sha(post.__file__) or parent['implementation'] != sha(post.candidate.__file__)
            or tuple(parent['controls']) != frozen.CONTROLS or parent['primary'] != frozen.PRIMARY
            or set(ARMS) != {'candidate', *frozen.CONTROLS, *ABLATIONS}
            or heads['heads'] != digests['trippy_heads'] or not heads['common_start']
            or digests['selector'] != heads['frozen_selector']
            or any(digests[k] != historical[k] for k in digests.keys() & historical.keys())):
        raise ValueError('Frozen English primary, decoder or TripPy assets changed')
    record = {'implementation': sha(__file__), 'parent': sha(PARENT), 'artifacts': digests,
              'mpnet': heads['mpnet'], 'arms': list(ARMS),
              'source': {Path(m.__file__).name: sha(m.__file__) for m in
                       (trippy, trippy.trippy, JOIN, RAW, ROUTE, TRANSPORT, post, shared, selectors,
                        post.candidate, post.previous.decoder, post.guard)}}
    if mode == 'venue_relative':
        from . import edit_closure_english_updates as updated
        record['updates'] = updated.identities(heads['mpnet'])
        record['arms'].extend(UPDATED_CONTROLS)
    elif mode != 'original':
        raise ValueError(f'Unknown frozen English candidate: {mode}')
    return record


@dataclass(frozen=True)
class Models:
    fitted: tuple
    heads: tuple
    route: tuple
    patterns: dict
    catalog: dict
    lean: dict
    robust: dict


def load_models(paths, mode='original'):
    lock = identities(mode)
    if paths.weights.name != MODEL_REVISION or sha(paths.weights/'model.safetensors') != lock['mpnet']:
        raise ValueError('The original frozen MPNet checkpoint is required')
    loaded, heads = shared.models(paths)
    lean, robust = joblib.load(paths.old_policy), joblib.load(paths.robust)
    if robust['provenance'] != selectors.robust.provenance(paths) or lean['integrity'] != JOIN.old.freeze_identity(paths):
        raise ValueError('The original learned English selectors changed')
    if mode == 'venue_relative':
        from .edit_closure_english_updates import load_route
        route = load_route(paths)
    else:
        route, _ = RAW.previous.fit(paths, loaded[0], loaded[-1])
    patterns = TRANSPORT.old.prior.consensus.patterns(route[0].venue_counts)
    return Models(loaded, heads, route, patterns, intake.read(paths.catalog)['catalog'], lean, robust)


def native_group(source, group, wanted):
    raw, acts, masks = [], {}, {}
    for name in sorted(wanted):
        original = source[name]
        row, actions = to_dialogue(name, original)
        row['dialogue_id'] = f'{GROUPS[group]}:{name}'
        raw.append(row)
        acts[row['dialogue_id']] = actions
        if group == 'metadata_taxi':
            masks[row['dialogue_id']], _ = past_taxi_prefixes(row, actions, original['messages'])
    return raw, acts, masks if group == 'metadata_taxi' else None


def response_values(event):
    return tuple(dict.fromkeys((*event.alternatives, *((event.clean,) if event.clean is not None else ()))))


def route_worlds(view, key, paid, messages, models):
    _, prefix, fields, _ = view
    turn = prefix[-1][0]
    stamps = ROUTE.past_tags(messages, turn)
    tagged = ROUTE.tagged_route(prefix, turn, stamps)
    text_route = TRANSPORT.choice.names.route.normalized_route(prefix, turn)
    request = ROUTE.selected_route(prefix, text_route, tagged)
    intent = TRANSPORT.intent.analyze(prefix, station_queries=True, require_reply=True)
    if not stamps and intent.transit is not None and not intent.explicit_taxi:
        text_route = request = None
    lines = {t: TRANSPORT.old.canonical(line) for t, _, line in prefix}
    text_anchors, anchors = (ROUTE.exact_witnesses(r, fields, lines) for r in (text_route, request))
    extractor, rankers = models.route[:2]
    (_, choices), _ = post.previous.decoder.addressed(prefix, fields, lines, extractor, rankers, models.catalog)
    witnesses = post.candidate.witnesses(prefix, fields, lines, extractor)
    start = TRANSPORT.METHODS.index('offered_venue')
    for event, versions in TRANSPORT.events(view, key, extractor, models.patterns):
        if event.field != paid:
            raise ValueError('The English prediction changed the paid address')
        base = versions[0 if stamps else start]
        text = ROUTE.replan(event, base, text_route, text_anchors, lines, shared_write=True)
        joint = ROUTE.replan(event, base, request, anchors, lines, shared_write=True)
        safe = post.guard.conserve(event, base, joint)
        aliased = post.previous.prior.completion.apply(event, safe, choices, lines, extractor.venue_counts,
                                                      allow_unwitnessed=True)
        initial = post.previous.decoder.normalize(event, aliased, lines, models.catalog)
        candidate = post.candidate.restore(event, initial, request, fields, lines, witnesses, models.catalog,
                                           extractor.venue_counts, typed_peer=True)
        yield event, dict(zip(LATE, (candidate, base, text, joint, safe, initial, versions[0]), strict=True))


def early_worlds(view, paid, models):
    _, prefix, fields, branches = view
    turn = prefix[-1][0]
    base, route = RAW.previous.route.baseline, RAW.previous.route.experiment
    names = RAW.candidate.names
    choice = TRANSPORT.choice
    consensus, spelling = TRANSPORT.old.prior.consensus, TRANSPORT.old.spelling
    request = route.normalized_route(prefix, turn)
    witnesses = route.witnesses(request, prefix, fields, paid, turn)
    lines = {t: TRANSPORT.old.canonical(line) for t, _, line in prefix}
    accepted = choice.explicit_venues(prefix, fields, paid, lines)
    name, _ = consensus.proposals(prefix, paid, request, models.route[0].venue_counts, models.patterns)
    for row, initial, evidence, proofs in branches:
        control = base.replan(row, initial, prefix, evidence, proofs)
        paired = route.replan(row, control, request, witnesses, route.ROUTE_ARMS[-1])
        source = route.infer_paid(row, paired, request, witnesses, prefix)
        joint = route.infer_paid(row, paired, request, witnesses, prefix, joint=True)
        cases = route.observation_classes(row, request[1]) if joint != source else ((row, False),)
        for event, protect in cases:
            yield event, {'joint_alias': AliasedWorld(control, ()),
                          'previous_route': AliasedWorld(source if protect else joint, ())}
        for event, *plans in names.cases(row, control, request, witnesses, prefix):
            yield event, {'prior': plans[-1]}
        for event, *plans in choice.cases(row, control, request, witnesses, prefix, fields, accepted, lines):
            final = plans[-1]
            yield event, {'previous_protection': plans[0], 'source_preserving': final,
                          'route_agreement': consensus.correct(event, final, name, lines),
                          'spelling_guard': spelling.correct(event, final, name, lines)}


def encode_option(option):
    return {'refer': option.copied_slot} if option.copied_slot is not None else option.atom


def matched_worlds(example, heads):
    _, _, gate, pointer = heads
    for row in example.frame.scenarios:
        scores, _, _ = shared.forecasts(row, heads)
        fixed = trippy.combine(row.pools, scores)['fixed_plan']
        matched = [trippy.options(example, row, i, True) for i in range(5)]
        logits = gate.predict_log_proba([features for _, _, features in matched])
        picked = tuple(trippy.trippy.choose(options, pointer.predict(x), dict(zip(gate.classes_, p)), gate.classes_)
                       for (options, x, _), p in zip(matched, logits, strict=True))
        yield row, (shared.output(row, fixed), picked)


def add(branches, method, response, state, plan):
    state, plan = tuple(state), tuple(plan)
    key = state, tuple(('refer', v['refer']) if isinstance(v, dict) else v for v in plan)
    branch = branches[method].setdefault(key, {'responses': [], 'state': state, 'plan': plan})
    branch['responses'].append(response)


def predict(frame, original, prefix, embedding, section, messages, models, *, candidate=None):
    case = frame.case
    public = candidate.public_frame(frame) if candidate is not None else frame
    parser, old, prior, base, _, span_model, correction, opened, guard, _ = models.fitted
    metadata = section == 'metadata'
    decoder = base['configuration'][section]['decoder']
    fields = case.fields
    spans = JOIN.predict_spans(span_model, prefix)
    hints = JOIN.field_text_hints(prefix, fields, spans)
    base_inputs = [trippy.complete.features(public, q, parser, old, decoder, metadata) for q in fields]
    controls = {m: fields.index(q) for m, q in JOIN.other_queries(public.rank).items()}
    seed = controls['frozen'] = base['select'].choose(base_inputs, controls)
    chosen, edits = candidate.prepare(public, prefix, section, messages, seed, models) if candidate is not None else (seed, None)
    paid = fields[chosen]
    if paid[1] >= case.turn:
        raise ValueError('An English read address cannot be current or future')
    inputs = np.column_stack((JOIN.query_features(public, fields, spans, hints, metadata), base_inputs,
                              base['select'].scores(base_inputs)))
    typed = JOIN.score(*models.route[:2], prefix)

    def joined_view(index):
        address = fields[index]
        observed = candidate.observed_frame(public, address, case.hidden[address]) if candidate is not None else frame
        update = JOIN.OpenUpdate(JOIN.StateCorrection(observed, address, parser, old, decoder, JOIN.SUPPORT, metadata),
                                 correction, spans, hints)
        joined = JOIN.record(observed, update, opened, guard, address, inputs[index], typed, spans, section)
        view = RAW.bundle(joined, observed.case.sources, prefix, {'fields': fields, 'controls': {'frozen': index}}, models.route)
        return joined, view

    joined, view = joined_view(chosen)
    branches = defaultdict(dict)
    addresses = dict.fromkeys((*LATE, *EARLY, *ABLATIONS), paid)
    key = case.dialogue, case.turn
    same_decoder = {}
    if edits is not None:
        for name, index in zip(UPDATED_CONTROLS, (seed, controls['ec2'], controls['mi']), strict=True):
            addresses[name] = fields[index]
            same_decoder.setdefault(index, []).append(name)
    for index in sorted({chosen, *same_decoder}):
        addr = fields[index]
        route_input = view if index == chosen else joined_view(index)[1]
        for event, plans in route_worlds(route_input, key, addr, messages, models):
            for response in response_values(event):
                base_plan = plans['candidate']
                if edits is not None and (index == chosen or any(m != 'original_frozen' for m in same_decoder[index])):
                    plan = edits.apply(event, response, base_plan)
                else:
                    plan = base_plan
                outputs = {m: base_plan if m == 'original_frozen' else plan for m in same_decoder.get(index, ())}
                if index == chosen:
                    outputs.update(plans, candidate=plan)
                for method, result in outputs.items():
                    add(branches, method, response, result.render(materialize(result.world, addr, response)), result.world.plan)
    for event, plans in early_worlds(view, paid, models):
        for observed in response_values(event):
            for method, plan in plans.items():
                add(branches, method, observed, plan.render(materialize(plan.world, paid, observed)), plan.world.plan)
    example = trippy.Example(joined, case.worlds[public.rank.start], spans, fields, public.rank.turn, embedding, public.case.sources)
    for event, plans in matched_worlds(example, models.heads):
        for observed in response_values(event):
            for method, plan in zip(ABLATIONS, plans, strict=True):
                add(branches, method, observed, shared.actual(plan, observed), [encode_option(p) for p in plan])
    control_traces = (*selectors.classic_arms(frame, original, parser, old, prior, base, section, paid, base_inputs),
                      *selectors.robust_arms(frame, spans, hints, inputs, controls, section, decoder,
                                             models.fitted, models.lean, models.robust, matched=chosen))
    for method, address, rows in control_traces:
        addresses[method] = address
        for observed, state, plan in rows:
            add(branches, method, observed, state, plan)
    expected = set(ARMS) | (set(UPDATED_CONTROLS) if edits is not None else set())
    if branches.keys() != expected:
        raise ValueError('The fixed English comparator roster changed')
    return {'key': (case.dialogue.split(':', 1)[1], None, case.turn),
            'arms': {m: {'reads': [addresses[m]], 'branches': list(rows.values())} for m, rows in branches.items()}}


def replay(source, group, roster, paths, models, *, candidate=None):
    wanted = {r['native_id']: {f['turn']: f['addresses'] for f in r['frames']} for r in roster}
    raw, acts, cues = native_group(source, group, wanted)
    parser, _, _, base, reader = models.fitted[:5]
    cache = paths.cache/group
    projected, matrix, _ = trippy.complete.projection(raw, acts, reader['vectorizer'], paths.weights, cache, parser, cues)
    features, _, _ = trippy.encode(raw, paths.weights, cache, parser['weight_sha'])
    embeddings = {(d, t): v for (d, t, _, _), v in zip(raw_text(raw), features, strict=True)}
    metadata = cues is not None
    section = 'metadata' if metadata else 'ordinary'
    support = trippy.complete.route_support(raw, source) if metadata else None
    frames = trippy.complete.verified_frames(projected, matrix, parser, support, base['configuration'][section]['boost'])
    originals = trippy.complete.verified_frames(projected, matrix, parser, support, 8.) if metadata else frames
    public = {row['dialogue_id']: row for row in raw}
    pending = {(n, t): addresses for n, turns in wanted.items() for t, addresses in turns.items()}
    for frame, original in zip(frames, originals, strict=True):
        case = frame.case
        if (case.dialogue, case.turn, case.fields) != (original.case.dialogue, original.case.turn, original.case.fields):
            raise ValueError('Original English decoder used a different native frame')
        native = case.dialogue.split(':', 1)[1]
        key = native, case.turn
        if key not in pending or set(map(tuple, pending.pop(key))) != set(case.fields):
            raise ValueError(f'The English model changed the frozen frame or address roster: {key}')
        prefix = JOIN.visible_prefix(public[case.dialogue], case.turn)
        yield predict(frame, original, prefix, embeddings[case.dialogue, case.turn], section,
                      source[native]['messages'][:case.turn] if metadata else (), models, candidate=candidate)
    if pending:
        raise ValueError(f'Missing {len(pending)} frozen English frames in {group}')


def predict_release(args, frozen):
    manifest = intake.read(args.input)
    groups = {}
    with TemporaryDirectory(prefix='editclosure-english-') as cache:
        paths = SimpleNamespace(data=args.crosswoz, past=args.multiwoz, features=args.features,
                                weights=args.weights, cache=Path(cache))
        mode = frozen.get('english_candidate', 'original')
        models = load_models(paths, mode)
        candidate = None
        if mode == 'venue_relative':
            from .edit_closure_english_updates import Candidate
            candidate = Candidate.load(models)
        for group in GROUPS:
            spec = manifest[group]
            source = intake.read_english(args.input.parent/spec['input'], spec.get('member'))
            groups[group] = list(replay(source, group, frozen['intake']['groups'][group]['roster'], paths, models, candidate=candidate))
            print(group, len(groups[group]), 'frames with frozen predictions', flush=True)
    return groups
