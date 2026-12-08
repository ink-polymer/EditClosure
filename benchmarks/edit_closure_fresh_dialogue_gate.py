"""Lock fresh dialogue rosters and rescore IID-25 and SGD noise predictions."""

from argparse import ArgumentParser
from collections import Counter
from inspect import getfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.io import atomic_json, sha
from . import edit_closure_bootstrap_tail as bootstrap_tail
from . import edit_closure_fresh_dialogue_scores as scoring
from . import edit_closure_fresh_english_alias_support as english_alias_read
from . import edit_closure_fresh_english_replay as english_replay
from . import edit_closure_fresh_english_venue_guard as english_guard
from . import edit_closure_fresh_sgd_confirmed as sgd_confirmed
from . import edit_closure_fresh_sgd_lifecycle as sgd_lifecycle
from . import edit_closure_fresh_sgd_noise as sgd_noise
from . import edit_closure_fresh_sgd_replay as sgd_replay
from . import edit_closure_fresh_sgd_restaurant as sgd_restaurant
from . import edit_closure_fresh_sgd_rideshare as sgd_rideshare
from . import edit_closure_holdout_intake as intake
from . import edit_closure_integer_bootstrap_tail as integer_tail
from . import edit_closure_mpnet_snapshot as mpnet_snapshot
from .results.edit_closure_directed_endpoints_20261124.verify import intervals as english_intervals
from .results.edit_closure_sgd_service_robust_20261125.verify import intervals as sgd_intervals


RESULTS = Path(__file__).resolve().parent/'results'
ENGLISH = RESULTS/'edit_closure_postread_source_20261125/history/freeze.json'
SGD = RESULTS/'edit_closure_sgd_request_calibration_20261125/history/freeze.json'
PROTOCOL = RESULTS/'edit_closure_paper_matrix_20261125/PROTOCOL.md'
CANDIDATE = 'candidate'
ENGLISH_MODES = (*english_replay.MODES, *english_guard.MODES, english_alias_read.MODE)
SAME_READ_ENGLISH = (*english_replay.LATE[1:], *english_replay.EARLY, *english_replay.ABLATIONS,
                     'robust_frozen', 'complete_same_read_fixed')
SAME_READ_SGD = ('matched_ec2', 'request_numeric', 'witness_then_calibrated')
SGD_UPDATES = sgd_replay.updates
SGD_LIFECYCLE_MODES = (sgd_lifecycle.MODE, sgd_rideshare.MODE, sgd_restaurant.MODE)
SGD_MODES = (*sgd_replay.MODES, sgd_confirmed.MODE, *SGD_LIFECYCLE_MODES)


def sgd_same_read(sgd_candidate):
    if sgd_candidate in SGD_LIFECYCLE_MODES:
        return {**sgd_same_read(sgd_confirmed.MODE), **sgd_lifecycle.ADDRESS_REFERENCE}
    if sgd_candidate == sgd_confirmed.MODE:
        return {**sgd_same_read(SGD_UPDATES.OFFER_BINDING_MODE), **sgd_confirmed.ADDRESS_REFERENCE}
    witness = SGD_UPDATES.witness_update
    if sgd_candidate in ('scoped_quantity', *SGD_UPDATES.WITNESS_MODES):
        refs = {**dict.fromkeys(SAME_READ_SGD, SGD_UPDATES.ORIGINAL),
                **dict.fromkeys((SGD_UPDATES.PRIOR_FILL, SGD_UPDATES.PRIOR_QUANTITY), SGD_UPDATES.FIXED_SCOPE)}
        if sgd_candidate in SGD_UPDATES.WITNESS_MODES:
            refs[witness.ROUTE_REFERENCE] = witness.SCOPED_REFERENCE
        if sgd_candidate in SGD_UPDATES.RESTAURANT_PROPERTY_MODES:
            refs[SGD_UPDATES.restaurant_property.FIXED_READ] = SGD_UPDATES.restaurant_property.BOOKING_REFERENCE
        if sgd_candidate == SGD_UPDATES.OFFER_BINDING_MODE:
            refs[SGD_UPDATES.OFFER_BINDING_REFERENCE] = CANDIDATE
        return refs
    if sgd_candidate == 'quantity_revision':
        return {**dict.fromkeys(SAME_READ_SGD, SGD_UPDATES.ORIGINAL), SGD_UPDATES.PRIOR_FILL: CANDIDATE}
    return dict.fromkeys(SAME_READ_SGD, CANDIDATE)


def sgd_update_controls(sgd_candidate):
    if sgd_candidate in SGD_LIFECYCLE_MODES:
        return (*sgd_update_controls(sgd_confirmed.MODE), *sgd_lifecycle.CONTROLS)
    if sgd_candidate == sgd_confirmed.MODE:
        return (*sgd_update_controls(SGD_UPDATES.OFFER_BINDING_MODE), *sgd_confirmed.CONTROLS)
    if sgd_candidate in SGD_UPDATES.RESTAURANT_PROPERTY_MODES:
        controls = (*SGD_UPDATES.WITNESS_CONTROLS, *SGD_UPDATES.restaurant_property.CONTROLS)
        return (*controls, SGD_UPDATES.OFFER_BINDING_REFERENCE) if sgd_candidate == SGD_UPDATES.OFFER_BINDING_MODE else controls
    return {'original': (), 'quantity_revision': SGD_UPDATES.CONTROLS,
            'scoped_quantity': SGD_UPDATES.SCOPED_CONTROLS,
            **dict.fromkeys(SGD_UPDATES.WITNESS_MODES, SGD_UPDATES.WITNESS_CONTROLS)}[sgd_candidate]


def fixed_noise_controls(sgd_candidate):
    return (*sgd_noise.FIXED_MATCHED, *sgd_update_controls(sgd_candidate))


def rules(english_candidate='original', sgd_candidate='original'):
    english = [*intake.read(ENGLISH)['controls'], *english_replay.ABLATIONS]
    if english_candidate not in ENGLISH_MODES:
        raise ValueError(f'Unknown frozen English candidate: {english_candidate}')
    if english_candidate != 'original':
        english.extend(english_replay.UPDATED_CONTROLS)
    sgd = {'controls': intake.read(SGD)['controls'], 'metrics': ['state'], 'same_address': list(SAME_READ_SGD)}
    if sgd_candidate not in SGD_MODES:
        raise ValueError(f'Unknown frozen SGD candidate: {sgd_candidate}')
    if sgd_candidate != 'original':
        sgd['controls'].extend(sgd_update_controls(sgd_candidate))
        sgd['same_address'] = list(sgd_same_read(sgd_candidate))
        sgd['address_reference'] = sgd_same_read(sgd_candidate)
    english_rule = {'controls': english, 'metrics': ['state', 'copy_source'], 'same_address': list(SAME_READ_ENGLISH)}
    if english_candidate == english_alias_read.MODE:
        english_rule['diagnostic_controls'] = [english_alias_read.REFERENCE]
    return {group: dict(sgd if domain == 'sgd' else english_rule) for group, domain in intake.GROUPS.items()}


def checked_intake(args):
    report = intake.build_report(args)
    if not report['all_ready_for_small_validation']:
        missing = [g for g, r in report['groups'].items() if not r['ready_for_validation']]
        raise ValueError(f'Cannot lock the five fresh cohorts. Missing eligible independent data: {missing}')
    return report


def pinned_protocol(english_candidate='original', sgd_candidate='original'):
    if english_candidate == english_alias_read.MODE:
        identity = english_alias_read.identities()
    elif english_candidate in english_guard.MODES:
        identity = english_guard.identities(english_candidate)
    else:
        identity = english_replay.identities(english_candidate)
    if sgd_candidate == sgd_restaurant.MODE:
        recipe, _, _ = sgd_restaurant.frozen_recipe()
        ride = recipe['parent']
        sgd_identity = {**sgd_replay.identities(SGD_UPDATES.OFFER_BINDING_MODE), 'lifecycle': ride['parent'],
                        'rideshare_count': ride, 'restaurant_read': recipe}
    elif sgd_candidate == sgd_rideshare.MODE:
        recipe, _, _ = sgd_rideshare.frozen_recipe()
        sgd_identity = {**sgd_replay.identities(SGD_UPDATES.OFFER_BINDING_MODE),
                        'lifecycle': recipe['parent'], 'rideshare_count': recipe}
    elif sgd_candidate == sgd_lifecycle.MODE:
        recipe, _, _ = sgd_lifecycle.frozen_recipe()
        sgd_identity = {**sgd_replay.identities(SGD_UPDATES.OFFER_BINDING_MODE), 'lifecycle': recipe}
    elif sgd_candidate == sgd_confirmed.MODE:
        recipe, _, _ = sgd_confirmed.frozen_recipe()
        sgd_identity = {**sgd_replay.identities(SGD_UPDATES.OFFER_BINDING_MODE), 'confirmed_repairs': recipe}
    else:
        sgd_identity = sgd_replay.identities(sgd_candidate)
    return {'source': sha(__file__), 'protocol': sha(PROTOCOL), 'stage': 'fresh_dialogue_iid25',
            'noise_rate': scoring.RATE, 'read_budget': 1, 'english_candidate': english_candidate,
            'sgd_candidate': sgd_candidate, 'rules': rules(english_candidate, sgd_candidate),
            'scoring_source': sha(scoring.__file__),
            'english_prediction': identity,
            'english_reader_snapshot': {'source': sha(mpnet_snapshot.__file__), 'revision': mpnet_snapshot.MODEL_REVISION,
                                        'files': dict(mpnet_snapshot.FILES)},
            'sgd_prediction': sgd_identity,
            'sgd_noise': {'source': sha(sgd_noise.__file__), 'original': sha(sgd_noise.original.__file__),
                          'receipt': sha(sgd_noise.REFERENCE),
                          'scenarios': {k: list(v) for k, v in sgd_noise.SCENARIOS.items()},
                          'seeds': list(sgd_noise.original.SEEDS), 'matched_controls': list(sgd_noise.MATCHED),
                          'fixed_decoder_controls': list(fixed_noise_controls(sgd_candidate))},
            'original_controls': {'english': sha(ENGLISH), 'sgd': sha(SGD)},
            'interval_code': {'english': sha(getfile(english_intervals)), 'sgd': sha(getfile(sgd_intervals)),
                              'tail_guard': sha(bootstrap_tail.__file__), 'integer_tail_guard': sha(integer_tail.__file__)}}


def replay_assets(path):
    plan = intake.read(path)
    if set(plan) != {'english', 'sgd'} or not all(isinstance(files, list) and files for files in plan.values()):
        raise ValueError('Plan must identify the frozen replay assets for both English and SGD')
    files = {domain: [(path.parent/rel).resolve() for rel in paths] for domain, paths in plan.items()}
    return {domain: {str(file): sha(file) for file in paths} for domain, paths in files.items()}


def intake_identity(report):
    groups = {group: {**details, 'input_files': sorted(details['input_files'].values())}
              for group, details in report['groups'].items()}
    return {**report, 'groups': groups}


def make_lock(args):
    report = checked_intake(args)
    return {**pinned_protocol(getattr(args, 'english_candidate', 'original'), getattr(args, 'sgd_candidate', 'original')),
            'intake': report, 'assets': replay_assets(args.plan)}


def check_lock(frozen, args):
    protocol = pinned_protocol(frozen.get('english_candidate', 'original'), frozen.get('sgd_candidate', 'original'))
    if any(frozen.get(k) != v for k, v in protocol.items()):
        raise ValueError('The evaluator, protocol or baseline registry changed after locking')
    if intake_identity(frozen['intake']) != intake_identity(checked_intake(args)):
        raise ValueError('The roster, source evidence or raw data changed after locking')
    assets = frozen['assets']
    if set(assets) != {'english', 'sgd'} or any(not v for v in assets.values()):
        raise ValueError('Frozen replay assets are missing')
    plan = getattr(args, 'plan', None)
    if plan is None:
        for domain in assets.values():
            for file, digest in domain.items():
                if sha(file) != digest:
                    raise ValueError(f'Frozen replay asset changed: {file}')
        return
    relocated = replay_assets(plan)
    for domain, files in assets.items():
        if Counter(files.values()) != Counter(relocated[domain].values()):
            raise ValueError(f'Frozen replay asset changed for the {domain} plan')


def locked_frames(roster):
    return {(r['native_id'], f.get('service'), f['turn']): (tuple(r['origin']), f)
            for r in roster for f in r['frames']}


def pair_rows(cohort, roster, rows, rule, references, vocab):
    # Group by original dialogue, across services and turns, for paired uncertainty.
    expected = locked_frames(roster)
    if expected.keys() != references.keys():
        raise ValueError(f'{cohort}: original labels failed to cover the locked roster')
    methods = [CANDIDATE, *rule['controls'], *rule.get('diagnostic_controls', ())]
    ordered = {}
    for r in rows:
        key = tuple(r['key'])
        if key not in expected or key in ordered:
            raise ValueError(f'{cohort}: unexpected or repeated frame {key!r}')
        source, frame = expected[key]
        truth = references[key]
        if r['arms'].keys() != set(methods):
            raise ValueError(f'{cohort}/{key}: a frozen comparison is missing or was added')
        if isinstance(truth, scoring.EnglishFrame) and sum(i >= 0 for i in truth.sources) != frame['copy_labels']:
            raise ValueError(f'{cohort}/{key}: original COPY labels changed')
        scores, addresses = [], []
        for method in methods:
            cell = r['arms'][method]
            reads = cell['reads']
            if (len(reads) != 1 or reads[0] not in frame['addresses']
                    or any(type(v) is not int for v in reads[0])):
                raise ValueError(f'{cohort}/{key}/{method}: expected one legal historical read')
            if method in rule['same_address']:
                reference_arm = rule.get('address_reference', {}).get(method, CANDIDATE)
                if reads != r['arms'][reference_arm]['reads']:
                    raise ValueError(f'{cohort}/{key}/{method}: a matched read address changed')
            if 'branches' not in cell:
                raise ValueError(f'{cohort}/{key}/{method}: terminal prediction branches are required')
            try:
                scores.append(scoring.score_arm(truth, tuple(reads[0]), cell['branches'], vocab,
                                                typed_refer=method == 'trippy_mpnet'))
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f'{cohort}/{key}/{method}: {e}') from e
            addresses.append(reads[0])
        ordered[key] = ({'key': [source], 'endpoints': frame.get('copy_labels', 0),
                         'frame': key, 'reads': addresses}, scores)
    if ordered.keys() != expected.keys():
        raise ValueError(f'{cohort}: incomplete paired replay ({len(ordered)} of {len(expected)} frames)')
    clusters, scores = zip(*(ordered[k] for k in expected), strict=True)
    return clusters, np.asarray(scores)


def paired_differences(rows, scores):
    # Reuse the scoring precision at the cluster level before either bootstrap
    # implementation or its tail check treats numerical cancellation as a win.
    diff = scores[:, :1] - scores[:, 1:]
    diff[np.abs(diff) < 1e-12] = 0.
    positions = {}
    for i, row in enumerate(rows):
        positions.setdefault(row['key'][0], []).append(i)
    units, copy_labels = [], []
    for indices in positions.values():
        block = diff[indices]
        total = block.sum(axis=0)
        zero = np.abs(total) < 1e-12
        diff[indices] = np.where(zero, 0., block)
        units.append(np.where(zero, 0., total))
        copy_labels.append(sum(rows[i].get('endpoints', 0) for i in indices))
    return diff, np.asarray(units), np.asarray(copy_labels)


def nonpositive_draws(totals):
    """Count disjoint sufficient events for a nonpositive paired bootstrap sum."""
    n = len(totals)
    positive = totals[totals > 0.]
    others = n-len(positive)
    if not len(positive):
        return others**n
    negative = np.sort(totals[totals < 0.])
    full = np.searchsorted(negative, -positive, side='right').tolist()
    half = np.searchsorted(2*negative, -positive, side='right').tolist()
    # With one fixed positive draw, the other draws can offset it with
    # one full-magnitude or two half-magnitude negatives. The complement
    # has no full-magnitude draw and at most one half-only draw.
    subtotal = 0
    total = others**(n-1)
    for (strong, covered), count in Counter(zip(full, half, strict=True)).items():
        outside = others-covered
        half_only = covered-strong
        misses = outside**(n-1)
        if half_only:
            misses += (n-1)*half_only * outside**(n-2)
        subtotal += count*(total-misses)
    return others**n+n*subtotal


def guard_mixed_tail(units, copy_labels, bands, family):
    """Keep a signed bound only if these mixed-sign events cannot refute it."""
    n = len(units)
    draws = n**n
    for contrast, metric in np.argwhere((bands[..., 1] > 0.) | (bands[..., 2] < 0.)):
        lower = bands[contrast, metric, 1] > 0.
        signed = units[:, contrast, metric] if lower else -units[:, contrast, metric]
        if not ((signed < 0.).any() and (signed > 0.).any()):
            continue
        denominator = draws
        events = nonpositive_draws(signed)
        if metric == 1:
            # All denominator-free draws are in the no-positive event. The
            # COPY score is defined conditional on drawing a labeled endpoint.
            invalid = int(np.count_nonzero(copy_labels == 0))**n
            if np.any(signed[copy_labels == 0] != 0.):
                raise ValueError('A dialogue without COPY labels has a paired COPY difference')
            events -= invalid
            denominator -= invalid
        if denominator > 0 and events * 40 * family > denominator:
            bands[contrast, metric, 1 if lower else 2] = 0.
    return bands


def comparisons(rows, scores, rule, family):
    metrics, controls = rule['metrics'], rule['controls']
    diff, units, labels = paired_differences(rows, scores)
    sized = len(units) >= 2
    if 'copy_source' in metrics:
        # An English bootstrap replicate can have zero COPY labels. Keep that
        # interval indeterminate if the original procedure cannot estimate it.
        labeled = len({r['key'][0] for r in rows if r['endpoints']}) >= 2
        with np.errstate(invalid='ignore', divide='ignore'):
            bands = english_intervals(rows, diff, family).transpose(1, 2, 0)
        eligible = [sized, labeled]
    else:
        bands = sgd_intervals(rows, diff[:, :, 0], family)[0][:, None]
        eligible = [sized]
    bands = guard_mixed_tail(units, labels, bootstrap_tail.guard_zero(rows, diff, bands, family), family)
    bands = integer_tail.guard_integer_tail(units, labels, bands, family)
    # Intervals are in percentage points. Mixed nonzero clusters can also
    # cancel inside an individual replicate or in the point estimate.
    bands[np.abs(bands) < 1e-10] = 0.
    denoms = [len(rows), sum(r['endpoints'] for r in rows)][:len(metrics)]
    point = 100. * scores.sum(axis=0).T / np.asarray(denoms)[:, None]
    result = {}
    for i, metric in enumerate(metrics):
        outcomes = {}
        for j, control in enumerate(controls):
            delta, lo, hi = bands[j, i]
            estimated = eligible[i] and bool(np.isfinite([lo, hi]).all())
            if not estimated:
                status = 'insufficient_evidence'
            elif lo > 0.:
                status = 'win'
            elif hi < 0.:
                status = 'loss'
            elif lo == hi == 0.:
                status = 'tie'
            else:
                status = 'inconclusive'
            outcomes[control] = {'baseline_pct': float(point[i, j + 1]), 'delta_pp': float(delta),
                                 'ci_pp': [float(lo), float(hi)] if estimated else None,
                                 'verdict': status, 'passed': status == 'win'}
        result[metric] = {'candidate_pct': float(point[i, 0]), 'denominator': denoms[i], 'comparisons': outcomes}
    return result


def record_iid_pairs(rows, scores, rule, summary):
    """Expose the validated score numerators and the paired wins and regressions."""
    methods = [CANDIDATE, *rule['controls'], *rule.get('diagnostic_controls', ())]
    metrics = rule['metrics']
    origin_indices = {origin: i for i, origin in enumerate(dict.fromkeys(row['key'][0] for row in rows))}
    membership = [origin_indices[row['key'][0]] for row in rows]
    differences = scores[:, :1] - scores[:, 1:]
    differences[np.abs(differences) < 1e-12] = 0.
    totals = np.zeros((len(origin_indices), len(methods)-1, len(metrics)))
    np.add.at(totals, membership, differences)
    for i, method in enumerate(methods[1:]):
        field = 'comparisons' if i < len(rule['controls']) else 'diagnostic_comparisons'
        for j, metric in enumerate(metrics):
            summary[metric][field][method].update(
                improved_frames=int(np.count_nonzero(differences[:, i, j] > 0.)),
                regressed_frames=int(np.count_nonzero(differences[:, i, j] < 0.)),
                improved_dialogues=int(np.count_nonzero(totals[:, i, j] >= 1e-12)),
                regressed_dialogues=int(np.count_nonzero(totals[:, i, j] <= -1e-12)),
            )
    return {'methods': methods, 'metrics': metrics, 'dialogues': len(origin_indices),
            'frames': [{'key': row['frame'], 'origin': row['key'][0], 'copy_labels': row['endpoints'],
                        'reads': row['reads'], 'expected_correct': values.tolist()}
                       for row, values in zip(rows, scores, strict=True)]}


def evaluate(frozen, replay, references, vocab):
    locked_rules = frozen['rules']
    if replay['groups'].keys() != locked_rules.keys() or replay['stage'] != frozen['stage']:
        raise ValueError('Replay must cover all five frozen cohorts under IID-25')
    families = {domain: sum(len(r['controls'])*len(r['metrics']) for g, r in locked_rules.items()
                            if (intake.GROUPS[g] == 'sgd') == (domain == 'sgd'))
                for domain in ('english', 'sgd')}
    checked = {group: pair_rows(group, frozen['intake']['groups'][group]['roster'], replay['groups'][group], rule,
                                references[group], vocab)
               for group, rule in locked_rules.items()}
    diag_family = sum(len(r.get('diagnostic_controls', ()))*len(r['metrics']) for r in locked_rules.values())
    results, paired_replay = {}, {}
    for group, rule in locked_rules.items():
        rows, scores = checked[group]
        primary_end = 1+len(rule['controls'])
        family = families['sgd' if intake.GROUPS[group] == 'sgd' else 'english']
        result = comparisons(rows, scores[:, :primary_end], rule, family)
        if diagnostic := rule.get('diagnostic_controls'):
            probe = comparisons(rows, np.concatenate((scores[:, :1], scores[:, primary_end:]), axis=1),
                                {**rule, 'controls': diagnostic}, diag_family)
            for metric, comparison in probe.items():
                result[metric]['diagnostic_comparisons'] = comparison['comparisons']
        paired_replay[group] = record_iid_pairs(rows, scores, rule, result)
        results[group] = result
    report = {'comparison_families': families, 'groups': results,
              'paired_replay': paired_replay,
              'all_dialogue_iid25_comparisons_passed': all(c['passed'] for g in results.values()
                                                          for m in g.values() for c in m['comparisons'].values()),
              'full_suite_ready': False}
    if diag_family:
        report['diagnostic_comparison_family'] = diag_family
    return report


def sgd_noise_index(rows, field, expected):
    indexed = {tuple(r['key']): r[field] for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != expected.keys():
        raise ValueError('SGD noise trace has missing, repeated or unexpected frames')
    return indexed


def sgd_seed_comparisons(rows, seed_hits, controls, family):
    """Report realized outcomes by seed using the same paired dialogue units."""
    origins = dict.fromkeys(r['key'][0] for r in rows)
    origin_indices = {key: i for i, key in enumerate(origins)}
    membership = [origin_indices[r['key'][0]] for r in rows]
    rule = {'metrics': ['state'], 'controls': controls}
    result = {}
    for seed, hits in zip(sgd_noise.original.SEEDS, seed_hits.transpose(2, 0, 1), strict=True):
        report = comparisons(rows, hits[:, :, None], rule, family)['state']
        gap = hits[:, :1] - hits[:, 1:]
        totals = np.zeros((len(origins), len(controls)), dtype=int)
        np.add.at(totals, membership, gap)
        for control, fields, dialogues in zip(controls, gap.T, totals.T, strict=True):
            comparison = report['comparisons'][control]
            del comparison['passed']
            comparison.update(improved_frames=int((fields > 0).sum()), regressed_frames=int((fields < 0).sum()),
                              improved_dialogues=int((dialogues > 0).sum()),
                              regressed_dialogues=int((dialogues < 0).sum()))
        result[str(seed)] = report
    return result


def score_sgd_arms(indexed, expected, references, rate, kind, family, matched, *, seed_family, no_read=False):
    methods = (CANDIDATE, *matched, *(('none',) if no_read else ()))
    if indexed.keys() != expected.keys() or references.keys() != expected.keys():
        raise ValueError('SGD noise arms and labels must cover the locked frames')
    clusters, values, addresses = [], [], []
    for key, (source, _) in expected.items():
        arms = indexed[key]
        if arms.keys() != set(methods):
            raise ValueError(f'SGD noise control coverage changed at {key}')
        try:
            values.append([sgd_noise.arm_score(references[key], key, arms[m], m, rate, kind) for m in methods])
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f'SGD noise trace at {key}: {e}') from e
        clusters.append({'key': [source], 'endpoints': 0})
        addresses.append([arms[m]['reads'] for m in methods])
    expectations = np.array([[[arm['expected']] for arm in row] for row in values])
    rule = {'metrics': ['state'], 'controls': matched}
    summary = comparisons(clusters, expectations[:, :1+len(matched)], rule, family)['state']
    seed_hits = np.array([[arm['seeds'] for arm in row] for row in values])
    changed = np.array([[arm['changed'] for arm in row] for row in values])
    summary['seed_correct'] = dict(zip(methods, seed_hits.sum(axis=0).tolist(), strict=True))
    summary['changed_reads'] = dict(zip(methods, changed.sum(axis=0).tolist(), strict=True))
    summary['seed_comparisons'] = sgd_seed_comparisons(clusters, seed_hits[:, :1+len(matched)], matched, seed_family)
    if no_read:
        summary['no_read_reference_pct'] = float(100.*expectations[:, -1].mean())
    summary['replay_methods'] = list(methods)
    summary['per_frame'] = [{'key': key, 'reads': q, 'expected': points[:, 0].tolist(),
                             'seed_correct': realized.tolist(), 'changed_reads': altered.tolist()}
                            for key, q, points, realized, altered in zip(expected, addresses, expectations,
                                                                        seed_hits, changed, strict=True)]
    for i, baseline in enumerate(matched, 1):
        gap = expectations[:, 0, 0] - expectations[:, i, 0]
        summary['comparisons'][baseline].update(
            improved_frames=int((gap > 1e-12).sum()), regressed_frames=int((gap < -1e-12).sum()),
            seed_delta_pp=(100.*(seed_hits[:, 0] - seed_hits[:, i]).mean(axis=0)).tolist())
    return summary


def evaluate_sgd_noise(frozen, replay, references, controls):
    cohorts = [g for g, d in intake.GROUPS.items() if d == 'sgd']
    scenarios = replay['scenarios']
    if (replay['stage'] != 'fresh_sgd_noise' or scenarios.keys() != sgd_noise.SCENARIOS.keys()
            or any(groups.keys() != set(cohorts) for groups in scenarios.values())):
        raise ValueError('Replay must cover both SGD cohorts under all original noise scenarios')
    frames = {g: locked_frames(frozen['intake']['groups'][g]['roster']) for g in cohorts}
    mode = frozen.get('sgd_candidate', 'original')
    fixed_methods = fixed_noise_controls(mode)
    family = len(scenarios)*len(cohorts)*len(sgd_noise.MATCHED)
    fixed_family = len(scenarios)*len(cohorts)*len(fixed_methods)
    fixed_replay = replay.get('fixed_decoder')
    fixed_required = 'fixed_decoder_controls' in frozen.get('sgd_noise', {})
    seed_family = len(sgd_noise.original.SEEDS) * (family + (fixed_family if fixed_replay is not None or fixed_required else 0))
    fixed = {}
    if fixed_replay is not None:
        if fixed_replay.keys() != set(cohorts):
            raise ValueError('Fixed SGD noise controls must cover both locked cohorts')
        for g in cohorts:
            fixed[g] = sgd_noise_index(fixed_replay[g], 'arms', frames[g])
            for key, arms in fixed[g].items():
                if arms.keys() != {CANDIDATE, *fixed_methods}:
                    raise ValueError(f'Fixed SGD noise controls are incomplete at {key}')
                if any(m in arms and arms[m]['reads'] != arms[b]['reads'] for m, b in sgd_same_read(mode).items()):
                    raise ValueError(f'Fixed SGD noise matched read address changed at {key}')
    candidates = {name: {g: sgd_noise_index(scenarios[name][g], 'arm', frames[g]) for g in cohorts}
                  for name in scenarios}
    if fixed and any(fixed[g][k][CANDIDATE] != arm for by_group in candidates.values()
                     for g, indexed in by_group.items() for k, arm in indexed.items()):
        raise ValueError('Fixed SGD candidate changed across noise scenarios')
    result, fixed_result = {}, {}
    for name, (rate, kind) in sgd_noise.SCENARIOS.items():
        result[name], fixed_result[name] = {}, {}
        for g in cohorts:
            candidate = candidates[name][g]
            original = controls[g][rate]
            if original.keys() != frames[g].keys() or any(CANDIDATE in arms for arms in original.values()):
                raise ValueError('Original SGD noise controls must cover the locked frames')
            indexed = {k: {CANDIDATE: candidate[k], **original[k]} for k in frames[g]}
            result[name][g] = score_sgd_arms(indexed, frames[g], references[g], rate, kind, family,
                                             sgd_noise.MATCHED, seed_family=seed_family, no_read=True)
            if fixed:
                fixed_result[name][g] = score_sgd_arms(fixed[g], frames[g], references[g], rate, kind,
                                                       fixed_family, fixed_methods, seed_family=seed_family)
    original_passed = all(c['passed'] for groups in result.values() for r in groups.values()
                          for c in r['comparisons'].values())
    fixed_passed = bool(fixed) and all(c['passed'] for groups in fixed_result.values() for r in groups.values()
                                       for c in r['comparisons'].values())
    return {'comparison_family': family, 'seeds': list(sgd_noise.original.SEEDS), 'scenarios': result,
            'fixed_decoder_family': fixed_family, 'fixed_decoder_scenarios': fixed_result if fixed else {},
            'seed_comparison_family': seed_family,
            'all_original_sgd_noise_comparisons_passed': original_passed,
            'all_fixed_decoder_sgd_noise_comparisons_passed': fixed_passed,
            'all_sgd_noise_comparisons_passed': original_passed and (fixed_passed or not (fixed or fixed_required)),
            'full_suite_ready': False}


def noise_replay(predictions, cohorts, sgd_candidate='original'):
    if predictions['groups'].keys() != cohorts:
        raise ValueError('Frozen SGD predictions must cover both locked cohorts')
    paired = {g: [{'key': row['key'], 'arm': row['arms'][CANDIDATE]} for row in rows]
              for g, rows in predictions['groups'].items()}
    replay = {'stage': 'fresh_sgd_noise', 'scenarios': {name: paired for name in sgd_noise.SCENARIOS}}
    if predictions.get('stage') == sgd_replay.STAGE:
        methods = (CANDIDATE, *fixed_noise_controls(sgd_candidate))
        if any(not row['arms'].keys() >= set(methods) for rows in predictions['groups'].values() for row in rows):
            raise ValueError('Native SGD predictions must include all required fixed-decoder controls')
        replay['fixed_decoder'] = {
            g: [{'key': row['key'], 'arms': {m: row['arms'][m] for m in methods}}
                for row in rows] for g, rows in predictions['groups'].items()}
    return replay


def predict_english(args, frozen):
    mode = frozen.get('english_candidate')
    if mode == english_alias_read.MODE:
        reader = english_alias_read
    else:
        reader = english_guard if mode in english_guard.MODES else english_replay
    with mpnet_snapshot.verified_snapshot(args.weights) as weights:
        return reader.predict_release(SimpleNamespace(**{**vars(args), 'weights': weights}), frozen)


def predict_sgd(args, frozen):
    predictor = {sgd_lifecycle.MODE: sgd_lifecycle, sgd_confirmed.MODE: sgd_confirmed,
                 sgd_rideshare.MODE: sgd_rideshare, sgd_restaurant.MODE: sgd_restaurant}.get(
        frozen.get('sgd_candidate'), sgd_replay)
    return predictor.predict_release(args, frozen)


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    for action in ('lock', 'predict-english', 'predict-sgd', 'score', 'score-sgd-noise'):
        p = commands.add_parser(action)
        for name in ('input', 'crosswoz', 'multiwoz', 'multiwoz21', 'sgd', 'spoken-train-dev', 'spoken-test', 'output'):
            p.add_argument('--'+name, type=Path, required=True)
        p.add_argument('--plan', type=Path, required=action == 'lock')
    commands.choices['lock'].add_argument('--english-candidate', choices=ENGLISH_MODES, default='original')
    commands.choices['lock'].add_argument('--sgd-candidate', choices=SGD_MODES, default='original')
    commands.choices['predict-sgd'].add_argument('--lock', type=Path, required=True)
    for name in ('lock', 'weights', 'features'):
        commands.choices['predict-english'].add_argument('--'+name, type=Path, required=True)
    commands.choices['score'].add_argument('--sgd-predictions', type=Path)
    for action in ('score', 'score-sgd-noise'):
        for name in ('lock', 'replay'):
            commands.choices[action].add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.action == 'lock':
        atomic_json(args.output, make_lock(args))
        return
    frozen, lock_digest = intake.read(args.lock), sha(args.lock)
    check_lock(frozen, args)
    if args.action == 'predict-sgd':
        atomic_json(args.output, {'stage': sgd_replay.STAGE, 'lock': lock_digest,
                                  'groups': predict_sgd(args, frozen)})
        return
    if args.action == 'predict-english':
        atomic_json(args.output, {'stage': english_replay.STAGE, 'lock': lock_digest,
                                  'groups': predict_english(args, frozen)})
        return
    replay = intake.read(args.replay)
    if replay['lock'] != lock_digest:
        raise ValueError('Replay belongs to a different freeze')
    receipts = {'lock': lock_digest, 'replay': sha(args.replay)}
    cohorts = {g for g, d in intake.GROUPS.items() if d == 'sgd'}
    if args.action == 'score':
        if args.sgd_predictions:
            extra = intake.read(args.sgd_predictions)
            if (extra['lock'] != lock_digest or extra['stage'] != sgd_replay.STAGE
                    or extra['groups'].keys() != cohorts or replay['groups'].keys() != intake.GROUPS.keys() - cohorts):
                raise ValueError('Expected matched English and SGD packets for the same locked roster')
            replay['groups'].update(extra['groups'])
            receipts['sgd_predictions'] = sha(args.sgd_predictions)
        report = evaluate(frozen, replay, scoring.raw_references(args, frozen), scoring.english_vocabulary())
    else:
        if replay['stage'] == sgd_replay.STAGE:
            replay = noise_replay(replay, cohorts, frozen['sgd_candidate'])
            receipts['candidate_channel'] = 'fixed_iid25_decoder'
        report = evaluate_sgd_noise(frozen, replay, scoring.raw_references(args, frozen, cohorts),
                                    sgd_noise.original_controls(args, frozen, cohorts))
    atomic_json(args.output, {**receipts, **report})


if __name__ == '__main__':
    main()
