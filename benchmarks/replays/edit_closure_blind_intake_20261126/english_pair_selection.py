"""Replay conservative addressing and value-preserving COPY binding factorially."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_route_pair_binding as binding
from benchmarks.edit_closure_open_replan import opening
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_guard_transfer as selector
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_value as replay
from benchmarks.replays.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import atomic_json, sha


RUN, JOIN, RAW = replay.previous, replay.JOIN, replay.RAW
HERE = artifact_path(__file__).parent
EPS = 1e-12
CONTROLS = ('ec2', 'mi', 'analytic')
READERS = ('frozen', 'guarded', 'guarded_copy', *CONTROLS)
MATCHED = ('independent', 'fixed_plan', 'trippy_mpnet')
FIXED_ADDRESS = tuple(f'{m}_original_address' for m in MATCHED)
METHODS = (*READERS, *(f'{m}_bound' for m in READERS), *MATCHED, *FIXED_ADDRESS)
CONTRASTS = (('guarded', 'frozen'), ('frozen_bound', 'frozen'), ('guarded_bound', 'guarded'),
             ('guarded_bound', 'frozen'), ('guarded_bound', 'frozen_bound'),
             *(('guarded_bound', m) for m in (*CONTROLS, *(f'{m}_bound' for m in CONTROLS))),
             *(('guarded_copy_bound', m) for m in ('frozen', 'frozen_bound', 'guarded_bound', 'guarded_copy',
                                                   *CONTROLS, *(f'{m}_bound' for m in CONTROLS), *MATCHED, *FIXED_ADDRESS)))


def recover_copy(view, witnessed, paid, guarded):
    """Allow a switch when only the incumbent's simulated noisy COPY is unstable."""
    exact = np.isclose(view, 1., atol=EPS, rtol=0.)
    if not witnessed[paid] or not exact[paid, 2] or exact[paid, 3]:
        return guarded
    eligible = witnessed & exact[:, 4] & exact[:, 2] & exact[:, 3] & (view[:, 5] >= view[paid, 5]-EPS)
    if eligible.any():
        return int(np.where(eligible, view[:, 5], -np.inf).argmax())
    return guarded


def preserve_sources(event, plan, proposal, fields):
    """Permit adding a witnessed COPY address and preserve all existing ones."""
    if proposal is plan:
        return plan
    old, new = plan.world.plan, proposal.world.plan
    if any(isinstance(a, tuple) and a != b for a, b in zip(old[3:], new[3:], strict=True)):
        return plan
    if (opening(proposal.world) not in (None, event.field)
            or any(a != b and isinstance(b, tuple) and b not in fields for a, b in zip(old, new, strict=True))
            or binding.observe(plan, event) != binding.observe(proposal, event)):
        raise ValueError('Source completion changed displayed values or used a second or illegal read')
    return proposal


def context(public, prefix, section, models):
    parser, old, _, base, _, span_model, *_ = models.fitted
    fields = public.case.fields
    meta = section == 'metadata'
    decoder = base['configuration'][section]['decoder']
    spans = JOIN.predict_spans(span_model, prefix)
    hints = JOIN.field_text_hints(prefix, fields, spans)
    typed = JOIN.score(*models.route[:2], prefix)
    original = [RUN.trippy.complete.features(public, q, parser, old, decoder, meta) for q in fields]
    votes = {m: fields.index(q) for m, q in JOIN.other_queries(public.rank).items()}
    votes['frozen'] = base['select'].choose(original, votes)
    matrix = np.column_stack((JOIN.query_features(public, fields, spans, hints, meta), original,
                              base['select'].scores(original)))
    return decoder, spans, hints, typed, matrix, votes


def address(public, gold, prefix, messages, section, i, covariates, pair, embedding, models, ablations=False):
    case = public.case
    fields, key = case.fields, (case.dialogue, case.turn)
    paid = fields[i]
    decoder, spans, hints, typed, matrix, _ = covariates
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    actual = gold.case.hidden[paid]
    labeled = replay.add_label(public, paid, actual)
    update = JOIN.OpenUpdate(JOIN.StateCorrection(labeled, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    joined = JOIN.record(labeled, update, opened, guard, paid, matrix[i], typed, spans, section)
    view = RAW.bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': i}}, models.route)
    request, offers, lines = pair
    before, after, changes = {}, {}, []
    for event, plans in RUN.route_worlds(view, key, paid, messages, models):
        plan = plans['candidate']
        for value in RUN.response_values(event):
            if value in before:
                raise ValueError('The one-read response was enumerated twice')
            observed = replace(event, response=value)
            state = binding.observe(plan, observed)
            signature = RUN.ROUTE.public.source_signature(plan.world)
            before[value] = state, signature
            if request is None:
                continue
            proposal = binding.apply(observed, plan, request, lines, same_values=True, offers=offers)
            completed = preserve_sources(observed, plan, proposal, fields)
            picked = RUN.ROUTE.public.source_signature(completed.world)
            if signature != picked:
                after[value] = state, picked
                changes.append([value, signature, picked, plan.world.plan[3:], completed.world.plan[3:]])
    names = tuple(case.priors[paid][0])
    base_points, base_clean = replay.score(gold, paid, names, before)
    joined_points, joined_clean = replay.score(gold, paid, names, {**before, **after})
    unlabelled = sum((.25/len(names)*int(value in names)+.75*int(value == actual))*
                     sum(a < 0 <= b and c < 0 for a, b, c in zip(orig, new, gold.case.sources, strict=True))
                     for value, orig, new, *_ in changes)
    reference = {'expected': base_points.tolist(), 'clean': base_clean, 'bound': joined_points.tolist(),
                 'bound_clean': joined_clean, 'read': paid, 'copy_changes': changes, 'unlabelled': unlabelled}
    if ablations:
        rows = tuple(replace(r, reference=gold.case.reference) for r in joined.scenarios)
        example = RUN.trippy.Example(replace(joined, scenarios=rows), case.worlds[public.rank.start], spans,
                                     fields, public.rank.turn, embedding, gold.case.sources)
        typed = {'read': list(paid), 'scores': [reference['expected']], 'clean': [base_clean]}
        reference['matched'] = RUN.trippy.evaluate(example, models.heads, typed, True)
    return reference


def inspect(frame, prefix, messages, section, embedding, old, public_record, fit, locked, matched, models):
    public = replay.public_plan.public_frame(frame)
    case = public.case
    key, fields = (case.dialogue, case.turn), case.fields
    menu = [list(q) for q in fields]
    if menu != old['fields'] or menu != public_record['fields'] or any(q[1] >= case.turn for q in fields):
        raise ValueError(f'The original causal address menu changed at {key}')
    covariates = context(public, prefix, section, models)
    choices = {n: covariates[-1][n] for n in ('frozen', *CONTROLS)}
    if any(i != old['selected'][n] for n, i in choices.items()) or choices['frozen'] != public_record['frozen']:
        raise ValueError(f'A matched selector changed at {key}')
    features, witnessed = np.asarray(public_record['stability']), np.asarray(public_record['witnessed'])
    q = selector.decide(features, witnessed, np.asarray(fit['feature_forecasts']), choices['frozen'])[-1]
    if q != locked['choices']['uniform_agreement']:
        raise ValueError(f'The guarded public decision did not reproduce at {key}')
    choices['guarded'] = q
    recover = recover_copy(features, witnessed, choices['frozen'], q)
    choices['guarded_copy'] = recover
    lines = {t: RUN.TRANSPORT.old.canonical(s) for t, _, s in prefix}
    request = binding.evidence(prefix, fields, lines, models.route[0])
    _, offers = binding.route.proven_venues(prefix, fields, lines, models.route[0]) if request is not None else ({}, {})
    scored = {i: address(public, frame, prefix, messages, section, i, covariates, (request, offers, lines), embedding,
                         models, i in (choices['frozen'], recover)) for i in sorted(set(choices.values()))}
    for i, row in scored.items():
        np.testing.assert_allclose(row['expected'], old['expected'][i], atol=EPS, rtol=0., err_msg=str(key))
        if list(row['clean']) != old['clean'][i]:
            raise ValueError(f'A factual branch changed at {key}')
    old_matched = scored[choices['frozen']]['matched']
    if list(old_matched['read']) != matched['read']:
        raise ValueError(f'The same-start controls changed address at {key}')
    for name in MATCHED:
        np.testing.assert_allclose(old_matched['expected'][name], matched['expected'][name], atol=EPS, rtol=0., err_msg=str(key))
        if list(old_matched['clean'][name]) != matched['clean'][name]:
            raise ValueError(f'A same-start control changed factual score at {key}/{name}')
    state, clean = {}, {}
    for name, i in choices.items():
        row = scored[i]
        state[name], clean[name] = row['expected'], row['clean']
        state[f'{name}_bound'], clean[f'{name}_bound'] = row['bound'], row['bound_clean']
    for name, original in zip(MATCHED, FIXED_ADDRESS, strict=True):
        state[name], clean[name] = (scored[recover]['matched'][kind][name] for kind in ('expected', 'clean'))
        state[original], clean[original] = (old_matched[kind][name] for kind in ('expected', 'clean'))
    return {'key': key, 'endpoints': old['endpoints'], 'choices': choices, 'legal': fields,
            'expected': state, 'clean': clean, 'addresses': scored}


def summarize(rows, family):
    delta = np.asarray([[np.subtract(r['expected'][p], r['expected'][b]) for p, b in CONTRASTS] for r in rows])
    delta[np.abs(delta) < EPS] = 0.
    bands = intervals(rows, delta, family).transpose(1, 2, 0)
    counts = [len(rows), sum(r['endpoints'] for r in rows)]
    absolute = {n: (100.*np.asarray([r['expected'][n] for r in rows]).sum(axis=0)/counts).tolist() for n in METHODS}
    cells = {f'{p}/{b}': {'paired_pp': bands[i].tolist(), 'regressions': (delta[:, i] < 0.).sum(axis=0).tolist(),
                          'improvements': (delta[:, i] > 0.).sum(axis=0).tolist()}
             for i, (p, b) in enumerate(CONTRASTS)}
    kinds = {p: sum(r['addresses'][r['choices'][p]]['unlabelled'] for r in rows) for p in READERS}
    return {'accuracy': absolute, 'contrasts': cells, 'new_unlabelled_copy_mass': kinds, 'records': rows}


def run(paths):
    training = RUN.BASE
    for key, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                     'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                     'training': 'edit_closure_venue_crossfit_20261124/development.json',
                     'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, key, training/rel)
    models = replay.load(paths)
    intake = RUN.intake
    original = intake.read_english(paths.data/'val.json.zip', 'val.json')
    archive = {'scores': HERE/'english-read-value-development.json', 'features': HERE/'english-read-stability-features.json',
               'training_only': HERE/'english-read-stability-training-evaluation.json', 'guard': HERE/'english-read-guard-transfer.json',
               'matched': RUN.shared.PREVIOUS/'development.json'}
    stamps = {n: sha(v) for n, v in archive.items()}
    raw = {n: intake.read(p) for n, p in archive.items()}
    if raw['guard']['source'] != sha(selector.__file__) or any(stamps[n] != raw['guard']['inputs'][n]
                                                               for n in ('scores', 'features', 'training_only')):
        raise ValueError('The public selector inputs changed after the development replay')
    family = raw['guard']['family']+2*len(CONTRASTS)*len(raw['scores']['groups'])
    parser, _, _, base, reader = models.fitted[:5]
    groups = {}
    for _, section, dialogues, frames in JOIN.old.partitions(paths, 'val', parser, base, reader['vectorizer']):
        if section == 'metadata':
            dense, _, _ = RUN.trippy.encode(dialogues, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
        else:
            texts, digest = RUN.trippy.text_bundle(dialogues)
            dense, _ = RUN.trippy.cached(paths.features/'embeddings', 'val', texts, digest, parser['weight_sha'])
        embeddings = {(d, t): vector for (d, t, _, _), vector in zip(RUN.raw_text(dialogues), dense, strict=True)}
        sources = {d['dialogue_id']: d for d in dialogues}
        reference = [raw['scores']['groups'][section]['records'], raw['features']['groups'][section],
                     raw['training_only']['groups'][section]['records'], raw['guard']['groups'][section]['decisions'],
                     raw['matched']['records'][section]]
        lookups = [{tuple(r['key']): r for r in table} for table in reference]
        rows = []
        for j, frame in enumerate(frames, 1):
            d, t = frame.case.dialogue, frame.case.turn
            prefix = JOIN.visible_prefix(sources[d], t)
            messages = original[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            refs = [index.pop((d, t)) for index in lookups]
            rows.append(inspect(frame, prefix, messages, section, embeddings[d, t], *refs, models))
            if j % 40 == 0 or j == len(frames):
                print(section, j, '/', len(frames), 'complete', flush=True)
        if any(lookups):
            raise ValueError('The factorial replay omitted reference frames')
        groups[section] = summarize(rows, family)
        print(section, groups[section]['accuracy'], flush=True)
    atomic_json(paths.output, {'stage': 'development_factorial_diagnostic', 'read_budget': 1, 'noise': .25,
                               'source': sha(__file__), 'binding': sha(binding.__file__), 'family': family,
                               'inputs': stamps, 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use an unused output path')
    run(args)
