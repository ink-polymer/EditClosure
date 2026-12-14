"""Transfer the development-frozen one-read combination to the archived English groups."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_fresh_dialogue_gate import comparisons
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_pair_selection as combo
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_stability as stability
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


RUN, JOIN, REPLAY = combo.RUN, combo.JOIN, combo.replay
HERE = artifact_path(__file__).parent
PRIMARY = 'guarded_copy_bound'
ARCHIVE = REPLAY.ROOT/'history/historical.json'
DEV = HERE/'english-pair-copy-recovery.json'
FEATURES = HERE/'english-read-stability-features.json'
COHORTS = {'crosswoz_test': 183, 'dstc9_public': 100, 'metadata_taxi': 76}
READERS = ('frozen', 'ec2', 'mi', 'analytic', 'guarded', 'guarded_copy')


def public_choices(features, witnessed, paid):
    same = np.isclose(features, 1., atol=combo.EPS, rtol=0.)
    source = same[:, 2] & same[:, 3]
    eligible = witnessed & witnessed[paid] & same[:, 4] & source & source[paid]
    eligible[paid] = True
    guarded = combo.selector.fitted.select(features[:, 5], paid, eligible)
    return guarded, combo.recover_copy(features, witnessed, paid, guarded)


def verify_selection():
    development = RUN.intake.read(DEV)
    if (development['stage'] != 'development_factorial_diagnostic' or development['inputs']['features'] != sha(FEATURES)
            or development['source'] != sha(combo.__file__) or development['binding'] != sha(combo.binding.__file__)
            or development['read_budget'] != 1 or development['noise'] != .25):
        raise ValueError('The historical method must match the measured development combination')
    features = RUN.intake.read(FEATURES)
    for section, group in development['groups'].items():
        remaining = {tuple(r['key']): r for r in features['groups'][section]}
        for row in group['records']:
            f = remaining.pop(tuple(row['key']))
            decided = public_choices(np.asarray(f['stability']), np.asarray(f['witnessed']), f['frozen'])
            if decided != (row['choices']['guarded'], row['choices']['guarded_copy']):
                raise ValueError('Pre-read branches did not reproduce from public evidence')
        if remaining:
            raise ValueError('Incomplete verification of the development selection')


def pool_bounds(scenarios, sources):
    """Best COPY count for each response in one legal address's candidate pools."""
    totals = np.zeros(2)
    for event in scenarios:
        rewards = tuple(np.array([float(target >= 0 and JOIN.signature(atom) == target) for atom, _ in options])
                        for target, options in zip((-1, -1, -1, *sources), event.pools, strict=True))
        chosen, _ = JOIN.preferred(event.pools, rewards, protect=False)
        # Verify the bindings before crediting the supervised upper bound.
        JOIN.state(event, chosen)
        totals += event.weight*np.array([sum(p[i] for p, i in zip(rewards, chosen, strict=True)),
                                         sum(p.max() for p in rewards)])
    return totals.tolist()


def old_pools(frame, public, covariates, q, models):
    """Rebuild the original five binding pools for the requested address and every response class."""
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    decoder, spans, hints, typed, matrix, _ = covariates
    field = frame.case.fields[q]
    labelled = REPLAY.add_label(public, field, frame.case.hidden[field])
    model = JOIN.OpenUpdate(JOIN.StateCorrection(labelled, field, parser, old, decoder, JOIN.SUPPORT, True),
                            correction, spans, hints)
    example = JOIN.record(labelled, model, opened, guard, field, matrix[q], typed, spans, 'metadata')
    return pool_bounds(example.scenarios, frame.case.sources)


def inspect(frame, raw, section, messages, embedding, reference, original, models):
    case = frame.case
    prefix = JOIN.visible_prefix(raw, case.turn)
    public = REPLAY.public_plan.public_frame(frame)
    fields = [list(q) for q in case.fields]
    if original['candidates'] != fields or original['source_labels'] != reference['endpoints']:
        raise ValueError('The historical legal address menu or endpoint count changed')
    if {t for _, t in fields} - {t for t, _, _ in prefix if t < case.turn}:
        raise ValueError('An archived read address is missing from the causal prefix')
    paid = fields.index(reference['read'])
    feats = stability.frame_features(frame, prefix, section, messages, {'fields': fields, 'selected': {'frozen': paid}}, models)
    guarded, recovery = public_choices(np.asarray(feats['stability']), np.asarray(feats['witnessed']), paid)
    covariates = combo.context(public, prefix, section, models)
    choices = {**{m: covariates[-1][m] for m in ('frozen', 'ec2', 'mi', 'analytic')},
               'guarded': guarded, 'guarded_copy': recovery}
    if choices['frozen'] != paid or any(fields[choices[name]] != original['selected'][name] for name in ('ec2', 'mi', 'analytic')):
        raise ValueError('A historical read baseline changed address')
    lines = {t: RUN.TRANSPORT.old.canonical(s) for t, _, s in prefix}
    request = combo.binding.evidence(prefix, case.fields, lines, models.route[0])
    _, offers = combo.binding.route.proven_venues(prefix, case.fields, lines, models.route[0]) if request is not None else ({}, {})
    # All legal addresses enter the diagnostic ceiling. Prediction chose one
    # address before the factual response or any terminal labels are used.
    traces = [combo.address(public, frame, prefix, messages, section, i, covariates, (request, offers, lines), embedding,
                            models, i in (paid, recovery)) for i in range(len(fields))]
    np.testing.assert_allclose(traces[paid]['expected'], reference['scores'][-1], atol=combo.EPS, rtol=0.)
    if list(traces[paid]['clean']) != reference['clean'][-1]:
        raise ValueError('The historical frozen output did not reproduce')
    results = dict(reference['controls'])
    for method, q in choices.items():
        results[method] = traces[q]['expected']
        results[f'{method}_bound'] = traces[q]['bound']
    for method in combo.MATCHED:
        results[f'{method}_shared_address'] = traces[recovery]['matched']['expected'][method]
        results[f'{method}_original_address'] = traces[paid]['matched']['expected'][method]
    result = {'key': [case.dialogue, case.turn], 'endpoints': reference['endpoints'], 'legal': fields, 'choices': choices,
              'read': fields[recovery], 'expected': results, 'clean': {m: traces[q]['bound_clean'] for m, q in choices.items()},
              'paired_source_changes': [t['copy_changes'] for t in traces],
              'selected_unlabelled': traces[recovery]['unlabelled'],
              'address_score': [t['bound'] for t in traces], 'public_route_pair': request is not None}
    if section == 'metadata':
        result['copy_pool_ceiling'] = [old_pools(frame, public, covariates, i, models) for i in range(len(fields))]
    return result


def summarize(rows, controls, family):
    methods = (PRIMARY, *controls)
    scores = np.asarray([[r['expected'][m] for m in methods] for r in rows])
    findings = comparisons(rows, scores, {'metrics': ['state', 'copy_source'], 'controls': controls}, family)
    differences = scores[:, :1]-scores[:, 1:]
    for i, metric in enumerate(findings):
        for j, name in enumerate(controls):
            entry = findings[metric]['comparisons'][name]
            entry['improved_frames'] = int((differences[:, j, i] > combo.EPS).sum())
            entry['regressed_frames'] = int((differences[:, j, i] < -combo.EPS).sum())
    maxima = np.array([np.asarray(r['address_score']).max(axis=0) for r in rows])
    caps = {'best_address_terminal': maxima.sum(axis=0).tolist()}
    if 'copy_pool_ceiling' in rows[0]:
        pools = np.array([np.asarray(r['copy_pool_ceiling']).max(axis=0) for r in rows])
        caps['best_address_old_pools_copy'] = pools.sum(axis=0).tolist()
        # Choose between the complete terminal decoder and the old-pool
        # oracle per frame. Their response-level candidate sets can differ.
        caps['best_address_or_terminal_copy'] = np.maximum(pools, maxima[:, 1:2]).sum(axis=0).tolist()
        caps['positive_source_frames'] = {
            'address_only': int((maxima[:, 1] > scores[:, 0, 1]+combo.EPS).sum()),
            'with_pool_oracle': int((pools[:, 0] > maxima[:, 1]+combo.EPS).sum()),
        }
    return {'statistics': findings, 'ceilings': caps, 'records': rows}


def run(paths):
    verify_selection()
    paths.output.mkdir()
    for key, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                     'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                     'training': 'edit_closure_venue_crossfit_20261124/development.json',
                     'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, key, RUN.BASE/rel)
    models = REPLAY.load(paths)
    lock = {'stage': 'historical_replay_freeze', 'source': sha(__file__), 'development': sha(DEV),
            'combined_policy': sha(combo.__file__), 'feature_code': sha(stability.__file__),
            'stability_model': sha(stability.stability.__file__), 'original_models': RUN.identities(),
            'archive': sha(ARCHIVE), 'read_budget': 1, 'noise': .25, 'cohorts': COHORTS}
    atomic_json(paths.output/'freeze.json', lock)
    archive, original = [RUN.intake.read(p) for p in (ARCHIVE, RUN.BASE/'edit_closure_complete_20261124/confirmation.json')]
    formerly = RUN.intake.read(ARCHIVE.with_name('freeze.json'))['controls']
    controls = [*formerly, *(m for m in READERS), *(f'{m}_bound' for m in READERS if m != 'guarded_copy'),
                *(f'{m}_{q}_address' for m in combo.MATCHED for q in ('shared', 'original'))]
    family = len(controls)*2*len(COHORTS)
    parser, _, _, frozen, reader = models.fitted[:5]
    meta_source = RUN.intake.read_english(paths.data/'train.json.zip', 'train.json')
    result = {}
    for group, section, raw, frames in JOIN.old.partitions(paths, 'test', parser, frozen, reader['vectorizer']):
        if len(frames) != COHORTS[group]:
            raise ValueError(f'The archived cohort changed size: {group}')
        gold = {tuple(r['key']): r for r in archive['records'][group]}
        known = {(r['dialogue'], r['turn']): r for r in original['records'][group]}
        dialogues = {r['dialogue_id']: r for r in raw}
        dense, _, _ = RUN.trippy.encode(raw, paths.weights, paths.cache/group, parser['weight_sha'])
        embeddings = {(d, t): x for (d, t, _, _), x in zip(RUN.raw_text(raw), dense, strict=True)}
        rows = []
        for i, frame in enumerate(frames, 1):
            d, t = frame.case.dialogue, frame.case.turn
            key = d, t
            messages = meta_source[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            rows.append(inspect(frame, dialogues[d], section, messages, embeddings[key], gold.pop(key), known.pop(key), models))
            if i % 40 == 0 or i == len(frames):
                print(group, i, '/', len(frames), 'frames', flush=True)
        if gold or known:
            raise ValueError(f'The historical replay omitted frames: {group}')
        result[group] = summarize(rows, controls, family)
        print(group, {m: r['candidate_pct'] for m, r in result[group]['statistics'].items()}, result[group]['ceilings'], flush=True)
    if result.keys() != COHORTS.keys():
        raise ValueError('The three archived cohorts did not all run')
    atomic_json(paths.output/'diagnostic.json', {'stage': 'historical_not_fresh', 'freeze': sha(paths.output/'freeze.json'),
                                                 'family': family, 'controls': controls, 'groups': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
