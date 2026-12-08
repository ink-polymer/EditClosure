"""Publish the paired tables from the admitted suite and the complete formal DAG run."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.analyze import write_csv
from experiments.io import atomic_json, read_checked_json, sha, sync_parent
from .edit_closure_formal_dag_report import METRICS
from .edit_closure_formal_preflight import verdict as paired_verdict
from .edit_closure_fresh_sgd_noise import SCENARIOS
from .edit_closure_holdout_intake import GROUPS


def paired_fields(band, verdict, candidate, baseline):
    delta, lo, hi = band
    if delta is not None and not isclose(candidate-baseline, delta, abs_tol=1e-9):
        raise ValueError('The paired point difference disagrees with the reported scores')
    return {'candidate_pct': candidate, 'baseline_pct': baseline, 'delta_pp': delta,
            'ci95_low_pp': lo, 'ci95_high_pp': hi, 'verdict': verdict}


def dialogue_metric(common, summary, family, field='comparisons'):
    for baseline, detail in summary.get(field, {}).items():
        lo, hi = detail['ci_pp'] or (None, None)
        yield {**common, 'baseline': baseline, 'denominator': summary['denominator'], 'comparison_family': family,
               **paired_fields((detail['delta_pp'], lo, hi), detail['verdict'],
                               summary['candidate_pct'], detail['baseline_pct']),
               **{k: detail[k] for k in ('improved_frames', 'regressed_frames',
                                        'improved_dialogues', 'regressed_dialogues') if k in detail}}


def dialogue_rows(iid, noise):
    if iid['groups'].keys() != GROUPS.keys():
        raise ValueError('The dialogue table must include all five admitted cohorts')
    primary = Counter()
    diagnostics = 0
    for group, metrics in iid['groups'].items():
        domain = 'sgd' if GROUPS[group] == 'sgd' else 'english'
        if metrics.keys() != ({'state'} if domain == 'sgd' else {'state', 'copy_source'}):
            raise ValueError(f'The dialogue table is missing metrics for {group}')
        for metric, report in metrics.items():
            common = {'task': 'dialogue', 'phase': 'independent', 'group': group, 'condition': 'iid25',
                      'metric': metric, 'paired_units': iid['paired_replay'][group]['dialogues']}
            primary[domain] += len(report['comparisons'])
            yield from dialogue_metric({**common, 'scope': 'primary'}, report, iid['comparison_families'][domain])
            if 'diagnostic_comparisons' in report:
                diagnostics += len(report['diagnostic_comparisons'])
                yield from dialogue_metric({**common, 'scope': 'diagnostic'}, report,
                                           iid['diagnostic_comparison_family'], 'diagnostic_comparisons')
    if primary != iid['comparison_families'] or diagnostics != iid.get('diagnostic_comparison_family', 0):
        raise ValueError('The dialogue comparison family is incomplete')

    cohorts = {group for group, domain in GROUPS.items() if domain == 'sgd'}
    seeds = set(map(str, noise['seeds']))
    for block, scope, family in (('scenarios', 'original', 'comparison_family'),
                                  ('fixed_decoder_scenarios', 'fixed_decoder', 'fixed_decoder_family')):
        if noise[block].keys() != SCENARIOS.keys():
            raise ValueError(f'The SGD noise table is missing scenarios: {block}')
        comparisons = 0
        for condition, groups in noise[block].items():
            if groups.keys() != cohorts:
                raise ValueError(f'The SGD noise table is missing cohorts: {block}/{condition}')
            for group, report in groups.items():
                common = {'task': 'sgd_noise', 'phase': 'independent', 'group': group, 'condition': condition,
                          'scope': scope, 'metric': 'state', 'paired_units': iid['paired_replay'][group]['dialogues']}
                comparisons += len(report['comparisons'])
                yield from dialogue_metric(common, report, noise[family])
                if report['seed_comparisons'].keys() != seeds:
                    raise ValueError(f'The SGD noise table is missing seeds: {block}/{condition}/{group}')
                for seed, summary in report['seed_comparisons'].items():
                    if summary['comparisons'].keys() != report['comparisons'].keys():
                        raise ValueError(f'The SGD noise baseline roster changed: {block}/{condition}/{group}/{seed}')
                    yield from dialogue_metric({**common, 'seed': int(seed)}, summary, noise['seed_comparison_family'])
                if 'no_read_reference_pct' in report:
                    candidate, baseline = report['candidate_pct'], report['no_read_reference_pct']
                    yield {**common, 'scope': 'no_read', 'baseline': 'none', 'denominator': report['denominator'],
                           **paired_fields((candidate-baseline, None, None), 'descriptive', candidate, baseline)}
        if comparisons != noise[family]:
            raise ValueError(f'The SGD noise comparison family is incomplete: {block}')


def statebench_rows(stage):
    report = stage['independent_rescreen']
    count = 0
    for cell in report['cells']:
        n, exact = cell['cases'], cell['exact']
        for arm, result in cell['comparisons'].items():
            count += 1
            yield {'task': 'statebench', 'phase': 'independent', 'group': cell['bucket'], 'condition': cell['family'],
                   'metric': 'whole_state_exact', 'baseline': arm, 'denominator': n, 'scope': result['rule'],
                   'comparison_family': report['family'],
                   **paired_fields(result['paired_pp'], result['verdict'], 100.*exact['projected']/n, 100.*exact[arm]/n)}
    if count != report['family']:
        raise ValueError('The independent StateBench comparison family is incomplete')
    for variant, row in stage['official_4k'].items():
        if row['cases'] <= 0 or row['exact'] != row['cases'] or row['paired_difference'] != 0.:
            raise ValueError(f'The official StateBench reference is not an exact tie: {variant}')
        yield {'task': 'statebench', 'phase': 'reference', 'group': 'official_4k', 'condition': variant,
               'metric': 'whole_state_exact', 'baseline': 'routed_nfsm', 'scope': 'per_case_equivalence',
               'denominator': row['cases'], **paired_fields((0., 0., 0.), 'tie', 100., 100.)}


def dag_screen_rows(stage, matrix):
    report = stage['independent_report']
    evidence = stage['independent_evidence']
    controls = set(matrix['methods'])-{'symbolic'}
    if (report['stage'] != 'independent_dag_screen' or report['lock'] != evidence['lock']
            or report['predictions'] != evidence['verified_packets']
            or set(report['predictions']) != controls | {'local_dag', 'symbolic'}
            or len(report['cases']) != evidence['cases']):
        raise ValueError('The independent DAG report differs from the verified prediction packets')

    horizons = set(map(str, matrix['horizons']))
    schedules = set(matrix['schedules'])
    groups = {cell: defaultdict(set) for cell in matrix['programs_per_group']}
    hits = Counter()
    for row in report['cases']:
        by_program = groups[row['cell']][row['program_id']]
        if (row['schedule'] in by_program or row['terminal_exact'].keys() != horizons
                or any(type(hit) is not bool for hit in row['terminal_exact'].values())):
            raise ValueError('The independent DAG report repeats or omits a trajectory result')
        by_program.add(row['schedule'])
        for horizon, hit in row['terminal_exact'].items():
            hits[row['cell'], int(horizon)] += hit
    if any(not programs or any(times != schedules for times in programs.values()) for programs in groups.values()):
        raise ValueError('The independent DAG report changed the program or schedule roster')

    expected = set(product(groups, matrix['horizons'], controls))
    family = report['family']
    if family != len(expected):
        raise ValueError('The independent DAG correction family changed')
    totals = {h: Counter() for h in horizons}
    for row in report['comparisons']:
        cell, h, control = row['cell'], row['horizon'], row['control']
        key = cell, h, control
        if key not in expected:
            raise ValueError(f'Unexpected or repeated independent DAG comparison: {key}')
        expected.remove(key)
        programs = len(groups[cell])
        n = len(schedules)*programs
        left = hits[cell, h]
        wins, losses = row['improved'], row['regressed']
        if (row['sources'] != programs or row['rows'] != n
                or not 0 <= wins <= left or not 0 <= losses <= n-left):
            raise ValueError(f'The independent DAG comparison has inconsistent paired counts: {key}')
        right = left-wins+losses
        totals[str(h)][control] += right
        outcome = paired_verdict(n, right, False, row['pp'])
        yield {'task': 'dag', 'phase': 'independent', 'group': cell, 'horizon': h, 'metric': METRICS[0],
               'baseline': control, 'paired_units': programs, 'denominator': n,
               'scope': 'exact_program_cluster_bonferroni_95', 'comparison_family': family,
               'improved_frames': wins, 'regressed_frames': losses,
               **paired_fields(row['pp'], outcome['verdict'], 100.*left/n, 100.*right/n)}
    if expected:
        raise ValueError(f'The report is missing {len(expected)} independent DAG comparisons')

    for cell, h in product(groups, matrix['horizons']):
        programs = len(groups[cell])
        n = len(schedules)*programs
        left = hits[cell, h]
        totals[str(h)]['symbolic'] += n
        delta = 100.*(left-n)/n
        band, outcome = ((delta, None, None), 'loss') if left < n else ((0., 0., 0.), 'tie')
        yield {'task': 'dag', 'phase': 'independent', 'group': cell, 'horizon': h, 'metric': METRICS[0],
               'baseline': 'symbolic', 'paired_units': programs, 'denominator': n,
               'scope': 'per_case_equivalence', 'improved_frames': 0, 'regressed_frames': n-left,
               **paired_fields(band, outcome, 100.*left/n, 100.)}
    if totals != report['original_terminal_exact']:
        raise ValueError('The independent DAG paired counts disagree with the original scores')


def dag_rows(dag, matrix):
    seeds = matrix['seeds']
    seed_views = (None, *seeds) if len(seeds) > 1 else (None,)
    expected = set(product(matrix['programs_per_group'], matrix['horizons'], (None, *matrix['schedules']),
                           METRICS, matrix['methods'], seed_views))
    family = len(matrix['programs_per_group'])*len(matrix['horizons'])*(len(matrix['methods'])-1)
    if dag['primary_family'] != family:
        raise ValueError('The formal DAG primary comparison family changed')
    for row in dag['comparison_rows']:
        seed = row.get('seed')
        key = (*(row[name] for name in ('cell', 'horizon', 'schedule', 'metric', 'control')), seed)
        corrected = row['interval'] == 'exact_program_cluster_bonferroni_95'
        primary = seed is None and row['schedule'] is None and row['metric'] == METRICS[0] and row['control'] != 'symbolic'
        if (key not in expected or row['programs'] != matrix['programs_per_group'][row['cell']]
                or row['seed_count'] != (len(seeds) if seed is None else 1)
                or corrected != primary):
            raise ValueError(f'Unexpected or repeated paired DAG result: {key}')
        expected.remove(key)
        yield {'task': 'dag', 'phase': 'formal' if seed is None else 'formal_seed', 'seed': seed,
               'group': row['cell'], 'horizon': row['horizon'],
               'schedule': row['schedule'], 'metric': row['metric'], 'baseline': row['control'],
               'paired_units': row['programs'], 'seed_count': row['seed_count'], 'scope': row['interval'],
               'comparison_family': family if corrected else None,
               'supported_records': row.get('supported_records', 0), 'improved_frames': row['improved_records'],
               'regressed_frames': row['regressed_records'],
               **paired_fields(row['pp'] or (None,)*3, row['verdict'], row['candidate_pct'], row['baseline_pct'])}
    if expected:
        raise ValueError(f'The paired DAG table is missing {len(expected)} comparisons')


def document_digest(path, verified):
    payload = path.read_bytes()
    if json.loads(payload) != verified:
        raise ValueError(f'The verified run receipt changed: {path.name}')
    return sha256(payload).hexdigest()


def write(root, admission, audited):
    """Publish only after verified admission and verified full DAG output."""
    tasks = admission['tasks']
    if admission['full_suite_ready'] is not True or not all(tasks[m]['passed'] for m in ('dialogue', 'statebench', 'dag')):
        raise ValueError('Complete independent admission is required before publishing the formal suite')
    admission_digest = document_digest(root/'admission.json', admission)
    predictions = sha(root/'independent-predictions.tar.gz')
    if predictions != admission['prediction_archive']['sha256']:
        raise ValueError('The retained independent prediction archive changed')
    dag_digest = document_digest(root/'dag-audit.json', audited)
    dag = read_checked_json(root/'dag-paired/comparisons.json', audited['paired_comparison_sha256'],
                            'The verified DAG comparison table changed')
    rows = [*dialogue_rows(tasks['dialogue']['iid'], tasks['dialogue']['noise']),
            *statebench_rows(tasks['statebench']), *dag_screen_rows(tasks['dag'], audited['matrix']),
            *dag_rows(dag, audited['matrix'])]
    if {row['task'] for row in rows} != {'dialogue', 'sgd_noise', 'statebench', 'dag'}:
        raise ValueError('The formal suite table is missing a task')
    output = root/'suite-results'
    with TemporaryDirectory(prefix='.suite-results-', dir=root) as temporary:
        staged = Path(temporary)/'results'
        staged.mkdir()
        write_csv(staged/'comparisons.csv', rows)
        counts = {task: dict(Counter(row['verdict'] for row in rows if row['task'] == task))
                  for task in sorted({row['task'] for row in rows})}
        phases = defaultdict(dict)
        for task, phase in sorted({(row['task'], row['phase']) for row in rows}):
            phases[task][phase] = dict(Counter(row['verdict'] for row in rows
                                              if (row['task'], row['phase']) == (task, phase)))
        receipt = {'stage': 'edit_closure_verified_suite_tables', 'source': sha(__file__),
                   'admission_sha256': admission_digest, 'dag_audit_sha256': dag_digest,
                   'independent_predictions_sha256': predictions,
                   'dag_paired_sha256': audited['paired_comparison_sha256'],
                   'csv_sha256': sha(staged/'comparisons.csv'), 'rows': len(rows), 'verdict_counts': counts,
                   'verdict_counts_by_phase': phases}
        atomic_json(staged/'report.json', receipt)
        if output.exists():
            if any(sha(output/name) != sha(staged/name) for name in ('comparisons.csv', 'report.json')):
                raise ValueError('Published suite results differ from the verified inputs')
        else:
            staged.rename(output)
            sync_parent(output)
