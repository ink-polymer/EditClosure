"""Recompute task-level EditClosure acceptance from locked evidence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tarfile import TarInfo, open as open_tar
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from experiments.audit import read_audited_evaluations
from experiments.io import atomic_binary, atomic_json, read_checked_json, sha
from . import edit_closure_dag_acceptance as dag_roster
from . import edit_closure_formal_dag as formal_dag
from . import edit_closure_fresh_dialogue_gate as dialogue
from .cross_syntax_data import integer_edit, read_bundle
from .cross_syntax_roles import ADD, ASSIGN, COPY, DEST_FIRST, INCREMENT, SET, SKIP, SOURCE_FIRST, lexical
from .evaluate_edit_closure_statebench_holdout import inputs_for
from .raw_statebench_data import IGNORED, NO_EDIT
from .results.edit_closure_paper_matrix_20261125 import revised_acceptance as prior
from .results.edit_closure_statebench_official_nfsm_20261125 import verify as official


RESULTS = dialogue.RESULTS
HISTORY = RESULTS/'full_reproduction_20261123'
HOLDOUT = RESULTS/'edit_closure_statebench_holdout_20261125'
NFSM = RESULTS/'edit_closure_statebench_official_nfsm_20261125'


def verdict(cases, baseline_exact, all_equal, band, *, same_route=False):
    if same_route and cases > 0 and baseline_exact == cases:
        return {'rule': 'per_case_equivalence', 'verdict': 'tie' if all_equal else 'loss', 'passed': all_equal}
    delta, lo, hi = band
    label = 'win' if lo > 0 else 'loss' if hi < 0 else 'tie' if lo == hi == delta == 0. else 'inconclusive'
    return {'rule': 'strict_paired_superiority', 'verdict': label, 'passed': cases > 0 and lo > 0}


def extract_archives(root, output, names, first_directory):
    for name in names:
        with open_tar(root/name, 'r:gz') as bundle:
            bundle.extractall(output, members=[m for m in bundle if Path(m.name).parts[:1] == (first_directory,)],
                              filter='data')


def role_operations(spec, frame, decisions):
    text, registers, values = lexical(spec, frame)
    label = decisions.get((text, len(registers), len(values)), SKIP)
    if label == SKIP:
        return NO_EDIT
    if label in (ASSIGN, INCREMENT) and len(registers) == len(values) == 1:
        return SET if label == ASSIGN else ADD, registers[0], values[0]
    if label in (DEST_FIRST, SOURCE_FIRST) and len(registers) == 2 and not values:
        a, b = registers if label == DEST_FIRST else registers[::-1]
        return COPY, a, b
    raise ValueError('Role decision is incompatible with its public input shape')


def shared_role_inputs(bundles, roster, matched, freeze, nfsm, nfsm_manifest, lock):
    """Confirm a shared-serialization diagnostic without comparing different prompt bytes."""
    learned_path = HOLDOUT/'learned'/'output'/'cross.json'
    learned_freeze = HOLDOUT/'learned-freeze.json'
    adapted = {(r['bucket'], r['key']): r for r in matched['records'] if r['surface'] == 'adapted'}
    receipt = official.read(learned_path)
    if (receipt['freeze'] != sha(learned_freeze) or receipt['matched'] != sha(freeze)
            or receipt['gate'] != matched['encoder_gate'] or not receipt['device'].startswith('NVIDIA A100')):
        raise ValueError('Unmatched role reader and candidate')
    if receipt['role_training'] != official.read(learned_freeze)['role_training']:
        raise ValueError('Role decision supervision changed')
    _, schemes, formats = read_bundle(bundles/'cross.jsonl')
    originals = inputs_for('cross', bundles, roster)
    if receipt['results'].keys() != formats.keys():
        raise ValueError('Incomplete released role formats')
    verified, grouped = [], defaultdict(list)
    for bucket, cases in formats.items():
        result = receipt['results'][bucket]
        entries = {(r['shape'], r['registers'], r['literals']): r['decision'] for r in result['reader']}
        if len(entries) != len(result['reader']):
            raise ValueError('Duplicate frozen role decision')
        report = {r['key']: r for r in result['cases']}
        _, reference_texts = originals[bucket, 'adapted']
        key = f'holdout_{bucket}_adapted'
        for case, text, n, prompt in zip(cases, reference_texts, nfsm['results'][key], nfsm_manifest['splits'][key], strict=True):
            actual = report.pop(case.case_id)
            reshaped = tuple(role_operations(schemes[bucket], frame, entries) for frame in case.frames)
            prediction = ('Track the current value of each variable after executing the assignments.\n'
                          +'\n'.join(integer_edit(e) for e in reshaped if e[0] != IGNORED)+'\nFinal state:')
            existing = adapted.pop((bucket, case.case_id))
            if (reshaped != case.reference_edits or prediction != text or prediction != prompt['text']
                    or (case.case_id, case.source_id, case.family) != (n['id'], n['source'], n['family'])
                    or actual['terminal'] != existing['predictions']['projected'] or not actual['exact']):
                raise ValueError(f'Role-normalized prompt or terminal differs at {bucket}/{case.case_id}')
            verified.append({'bucket': bucket, 'key': case.case_id, 'source': case.source_id, 'family': case.family,
                             'frames': len(reshaped), 'terminal': actual['terminal']})
            grouped[bucket, case.family].append((case.source_id, {**existing['exact'], 'official_nfsm': n['exact']}))
        if report or len(result['cases']) != len(cases):
            raise ValueError(f'Incomplete or duplicate role reports at {bucket}')
    if adapted or len(verified) != 260:
        raise ValueError('Incomplete adapted evidence')
    controls = lock['family_controls']
    cells = [{'bucket': b, 'family': f, 'cases': len(rows), 'exact': {m: sum(y[m] for _, y in rows) for m in ('projected', *controls)},
              'paired_pp': official.paired(rows, controls, lock)[0]} for (b, f), rows in sorted(grouped.items())]
    return {'stage': 'paired_shared_serialization_diagnostic', 'cases': verified, 'cells': cells,
            'reader_output': sha(learned_path), 'reader_freeze': sha(learned_freeze),
            'role_training': receipt['role_training'], 'family': lock['family']}


def statebench(scratch):
    original = prior.statebench()
    raw = prior.checked_holdout()
    holdout_freeze = HOLDOUT/'freeze.json'
    bundles, roster = scratch/'bundles', scratch/'roster.json'
    # Use the same immutable input snapshot as the per-vector verifier.
    with open_tar(HOLDOUT/'screening-inputs.tar.gz', 'r:gz') as package:
        expected = {'roster.json', *(f'bundles/{name}' for name in official.read(holdout_freeze)['bundles'])}
        files = [m for m in package if str(Path(m.name)) in expected]
        if len(files) != len(expected) or any(not m.isfile() for m in files):
            raise ValueError('StateBench input package is incomplete')
        package.extractall(scratch, members=files, filter='data')
    nfsm_path = NFSM/'remote'/'output'
    args = SimpleNamespace(results=nfsm_path, history=HISTORY, matched=HOLDOUT,
                           freeze=NFSM/'freeze.json', output=scratch/'four-control-replay.json')
    official.run(args)
    four = official.read(args.output)
    published = official.read(NFSM/'verified-results.json')
    for name in ('freeze', 'nfsm', 'matched_outputs', 'cells', 'family'):
        if four[name] != published[name]:
            raise ValueError(f'The four-control result did not reproduce: {name}')
    verified = {(r['bucket'], r['family']): r for r in raw['cells']}
    nfsm, manifest = (official.read(nfsm_path/n) for n in ('nfsm.json', 'manifest.json'))
    exact = Counter((split.removeprefix('holdout_').removesuffix('_raw'), r['family'])
                    for split, rows in nfsm['results'].items() if split.startswith('holdout_') and split.endswith('_raw')
                    for r in rows if r['exact'])
    cells = []
    for cell in four['cells']:
        old = verified.pop((cell['bucket'], cell['family']))
        if cell['cases'] != old['cases'] or any(cell['intervals_pp'][m][0] != r['paired_pp'][0]
                                                for m, r in old['comparisons'].items()):
            raise ValueError('The matched and four-control comparisons use different cases')
        counts = {m: r['baseline_exact'] for m, r in old['comparisons'].items()}
        counts['official_nfsm'] = exact[cell['bucket'], cell['family']]
        # checked_holdout verifies all routed vector pairs before reporting a cell.
        results = {m: {**verdict(cell['cases'], counts[m], m == 'routed_nfsm', band,
                                 same_route=m == 'routed_nfsm'), 'paired_pp': band, 'baseline_exact': counts[m]}
                   for m, band in cell['intervals_pp'].items()}
        cells.append({'bucket': cell['bucket'], 'family': cell['family'], 'cases': cell['cases'], 'comparisons': results})
    if verified or len(cells) != 25:
        raise ValueError('Incomplete StateBench acceptance cells')
    official_4k = {variant: data['splits']['official'] for variant, data in original['configurations'].items()}
    # statebench independently reconstructs and matches every prediction vector.
    equality = bool(official_4k) and all(c['cases'] > 0 and c['cases'] == c['exact'] and c['paired_difference'] == 0.
                                        for c in official_4k.values())
    matches = official.read(HOLDOUT/'matched/output/cross.json')
    shared = shared_role_inputs(bundles, roster, matches, holdout_freeze, nfsm, manifest, official.read(args.freeze))
    return {'official_4k': official_4k, 'official_same_route_passed': equality, 'encoder': raw['encoder'],
            'family': four['family'], 'raw_cells': cells, 'shared_role_diagnostic': shared,
            'passed': equality and all(v['passed'] for cell in cells for v in cell['comparisons'].values())}


def dag_archive(scratch, roster):
    location = HISTORY/'gpu'
    extract_archives(location, scratch, ('encoders.tar.gz', 'dag.tar.gz'), 'refined')
    receipt, config, files = read_audited_evaluations(scratch/'refined')
    if not receipt['complete'] or not receipt['strict_one_transition'] or not receipt['matched_main_comparisons']:
        raise ValueError('The frozen DAG control matrix is incomplete')
    scores = {}
    for result, _ in files.values():
        arm = scores.setdefault(result['method'], {})
        for r in result['records']:
            key = result['seed'], r['program_id'], r['schedule'], r['horizon']
            if key in arm:
                raise ValueError('The archived DAG results repeat a seed and trajectory')
            arm[key] = int(r['whole_state_exact'])
    candidate = scores['preserve_align']
    if any(p.keys() != candidate.keys() for p in scores.values()):
        raise ValueError('The DAG comparator changed its paired input')
    horizons = []
    for horizon in config['evaluation']['horizons']:
        keys = [k for k in candidate if k[3] == horizon]
        horizons.append({'horizon': horizon, 'paired_trajectories': len(keys),
                         'exact': {m: sum(p[k] for k in keys) for m, p in scores.items()}})
    original = files['seed_17/evaluation/preserve_align.json'][0]['records']
    longest = [r for r in original if r['horizon'] == max(config['evaluation']['horizons'])]
    failures = dict(Counter(r['first_failure'] for r in longest if not r['first_failure_censored']))
    roster_record = None
    if roster is not None:
        regenerated = scratch/'regenerated-dag-roster.json'
        dag_roster.freeze(regenerated)
        if sha(regenerated) != sha(roster):
            raise ValueError('The independent DAG roster did not reproduce')
        frozen = official.read(roster)
        roster_record = {'sha256': sha(roster), 'cases': len(frozen['cases']), 'horizons': frozen['horizons'],
                         'excluded_ids': frozen['excluded_ids'], 'groups': {c: len(v) for c, v in frozen['entries'].items()}}
    return {'stage': 'audited_archive', 'scope': 'original single-transition learned DAG matrix',
            'horizons': horizons, 'records_per_arm': len(candidate), 'verified_receipts': {p: s for p, (_, s) in files.items()},
            'archived_seeds': config['seeds'], 'formal_contract': formal_dag.contract(),
            'initial_exact': sum(r['initial_exact'] for r in longest), 'first_failure_step': failures,
            'independent_roster': roster_record, 'independent_small_validation': 'unscored' if roster_record else 'missing',
            'passed': False}


def read_dialogue_packet(path):
    payload = path.read_bytes()
    return json.loads(payload), sha256(payload).hexdigest()


def response_table(branches):
    table = {}
    for branch in branches:
        if not branch['responses']:
            raise ValueError('A dialogue prediction has an empty response branch')
        terminal = json.dumps({k: v for k, v in branch.items() if k != 'responses'},
                              sort_keys=True, allow_nan=False)
        for response in branch['responses']:
            # JSON canonicalizes tuples and lists while keeping ints and bools distinct.
            observation = json.dumps(response, allow_nan=False)
            if observation in table:
                raise ValueError('A dialogue prediction repeats a response')
            table[observation] = terminal
    return table


def verify_native_dialogue_predictions(submitted, reproduced):
    """Require equality of the sole read and every conditional terminal output."""
    if submitted.keys() != reproduced.keys():
        raise ValueError('Native replay did not reproduce the submitted dialogue groups')
    counts = {}
    for group, rows in reproduced.items():
        supplied = {json.dumps(r['key'], allow_nan=False): r['arms'] for r in submitted[group]}
        actual = {json.dumps(r['key'], allow_nan=False): r['arms'] for r in rows}
        if (len(supplied) != len(submitted[group]) or len(actual) != len(rows) or supplied.keys() != actual.keys()):
            raise ValueError(f'{group}: native replay did not reproduce the submitted frame roster')
        arms_seen, observations = 0, 0
        for key, arms in actual.items():
            if supplied[key].keys() != arms.keys():
                raise ValueError(f'{group}/{key}: native replay did not reproduce the submitted method roster')
            for method, arm in arms.items():
                packet = supplied[key][method]
                observed = response_table(arm['branches'])
                if (json.dumps(packet['reads'], allow_nan=False) != json.dumps(arm['reads'], allow_nan=False)
                        or response_table(packet['branches']) != observed):
                    raise ValueError(f'{group}/{key}/{method}: prediction differs from its frozen native replay')
                arms_seen += 1
                observations += len(observed)
        counts[group] = {'frames': len(actual), 'arms': arms_seen, 'responses': observations}
    return counts


def dialogue_acceptance(args):
    if args.dialogue_lock is None:
        return {'stage': 'missing_fresh_lock', 'required_groups': list(dialogue.intake.GROUPS), 'locked': 0, 'passed': False}
    lock, seal = read_dialogue_packet(args.dialogue_lock)
    dialogue.check_lock(lock, args)
    english, english_sha = read_dialogue_packet(args.english_replay)
    sgd, sgd_sha = read_dialogue_packet(args.sgd_predictions)
    cohorts = {g for g, domain in dialogue.intake.GROUPS.items() if domain == 'sgd'}
    if (english['lock'] != seal or english['stage'] != dialogue.english_replay.STAGE
            or sgd['lock'] != seal or sgd['stage'] != dialogue.sgd_replay.STAGE
            or english['groups'].keys() != dialogue.intake.GROUPS.keys() - cohorts or sgd['groups'].keys() != cohorts):
        raise ValueError('The prediction packets do not match the locked dialogue groups')
    english_rows = verify_native_dialogue_predictions(english['groups'], dialogue.predict_english(args, lock))
    sgd_rows = verify_native_dialogue_predictions(sgd['groups'], dialogue.predict_sgd(args, lock))
    english['groups'].update(sgd['groups'])
    references = dialogue.scoring.raw_references(args, lock)
    iid = dialogue.evaluate(lock, english, references, dialogue.scoring.english_vocabulary())
    noise = dialogue.evaluate_sgd_noise(lock, dialogue.noise_replay(sgd, cohorts, lock['sgd_candidate']), references,
                                        dialogue.sgd_noise.original_controls(args, lock, cohorts))
    return {'stage': 'fresh_dialogue_evaluated', 'locked': len(lock['rules']), 'lock': seal,
            'verified_predictions': {'english': english_sha, 'sgd': sgd_sha,
                                     'native_replay': {**english_rows, **sgd_rows}},
            'iid': iid, 'noise': noise, 'passed': iid['all_dialogue_iid25_comparisons_passed']
                                               and noise['all_sgd_noise_comparisons_passed']}


def add_statebench_rescreen(stage, campaign, scratch, *, collect_evidence=False):
    from . import edit_closure_statebench_rescreen as rescreen
    from . import score_verified_edit_closure_statebench as verified
    from .edit_closure_statebench_qwen_resume import ARMS
    args = verified.campaign_paths(campaign, HISTORY/'gpu', scratch/'independent-statebench-rescreen.json')
    lock = rescreen.checked_lock(args.lock)
    rescreen.verify_inputs(lock, args)
    rescreen.routed_packet(args)
    required = (args.projected, args.qwen, *(args.nfsm/f for f in ('manifest.json', 'tokens.npz', 'preparation.json', 'nfsm.json')))
    missing = [str(p.relative_to(campaign)) for p in required if not p.is_file()]
    stage['independent_rescreen'] = {'stage': 'locked', 'lock': sha(args.lock), 'missing_packets': missing}
    prepared = {'projected-cpu.json', 'nfsm-inputs/manifest.json', 'nfsm-inputs/tokens.npz', 'nfsm-inputs/preparation.json'}
    if missing:
        if prepared.isdisjoint(missing):
            stage['independent_evidence'] = verified.verify(args)
            if (args.nfsm/'nfsm.json').is_file():
                stage['verified_nfsm'] = verified.verify_nfsm(args)
        if args.qwen.is_file():
            stage['verified_qwen'] = verified.verify_qwen(args)
        return
    if collect_evidence:
        parts = args.qwen.with_name(args.qwen.name+'.parts')
        batch_receipts = {arm: {p.name: sha(p) for p in sorted((parts/name).glob('[0-9]*.json'))}
                          for name, arm in ARMS}
        preparation = sha(args.nfsm/'preparation.json')
    stage['independent_evidence'], stage['verified_qwen'] = verified.score(args)
    if collect_evidence:
        qwen = stage['verified_qwen']
        if any(len(files) != qwen['batches_per_arm'] for files in batch_receipts.values()):
            raise ValueError('The StateBench batch receipt roster changed during verification')
        qwen['batch_receipts'] = batch_receipts
        stage['nfsm_preparation_sha256'] = preparation
    report = official.read(args.output)
    stage['independent_rescreen'] = report
    stage['passed'] = stage['official_same_route_passed'] and report['passed']


def dag_inference_runtime(versions, cuda):
    return {'torch': versions['torch'], 'transformers': versions['transformers'], 'cuda': cuda}


def independent_dag_packets(args, *, collect_evidence=False):
    from . import edit_closure_dag_screen as screen
    from .edit_closure_dag_resume import checked_output

    lock, fit, roster = screen.inputs(args)
    seal = sha(args.lock)
    entries = {e['id']: e for rows in roster['entries'].values() for e in rows}
    expected, compiled = [], []
    for case in roster['cases']:
        gold = screen.reference_case(entries[case['program_id']], case)
        expected.append({'key': screen.case_key(case), 'input': screen.original.digest(case),
                         'states': [''.join(map(str, row)) for row in gold]})
        pred, _ = screen.candidate.execute(case['initial_prompt'], case['edit_prompts'], fit['fit']['table'])
        compiled.append({**expected[-1], 'states': [''.join(map(str, row)) for row in pred]})
    verified, trajectory_manifests, trajectory_receipts = {}, {}, {}
    neural_runtime, first_neural_arm = None, None
    for path in args.predictions:
        packet = screen.read(path)
        screen.verify_packet(packet, lock, seal)
        arm = packet['arm']
        if arm in verified:
            raise ValueError(f'Repeated independent DAG packet: {arm}')
        if arm in screen.REFERENCES:
            reference = compiled if arm == screen.CANDIDATE else expected
            if packet['rows'] != reference:
                raise ValueError(f'Independent {arm} packet differs from deterministic replay')
        else:
            parts = path.with_name(path.name+'.parts')
            if collect_evidence:
                files = (parts/f'{index:05d}.json' for index in range(len(roster['cases'])))
                trajectory_receipts[arm] = {file.name: sha(file) for file in files}
            digest = checked_output(path, packet, lock, seal, roster['cases'])
            manifest = read_checked_json(parts/'manifest.json', digest, 'The verified DAG manifest changed during inspection')
            runtime = dag_inference_runtime(manifest['versions'], manifest['cuda'])
            if neural_runtime is None:
                neural_runtime, first_neural_arm = runtime, arm
            elif runtime != neural_runtime:
                raise ValueError(f'DAG inference runtime differs between {first_neural_arm} and {arm}: '
                                 f'{neural_runtime} versus {runtime}')
            trajectory_manifests[arm] = digest
        verified[arm] = sha(path)
    result = {'lock': seal, 'verified_packets': verified, 'trajectory_manifests': trajectory_manifests,
              'missing_arms': [m for m in lock['arms'] if m not in verified],
              'cases': len(expected), 'vectors_per_arm': sum(len(row['states']) for row in expected),
              'candidate_exact_trajectories': sum(a == b for a, b in zip(compiled, expected, strict=True))}
    if neural_runtime is not None:
        result['neural_inference_runtime'] = neural_runtime
    if collect_evidence:
        result['trajectory_receipts'] = trajectory_receipts
    return result


def add_dag_screen(stage, args, scratch, *, collect_evidence=False):
    from . import edit_closure_dag_screen as screen

    paths = args.dag_predictions
    if paths is None:
        paths = [args.dag_lock.parent/name for name in ('candidate.json', 'exact-reference.json')]
    run = SimpleNamespace(roster=args.dag_roster, fit=args.dag_fit, lock=args.dag_lock, predictions=paths,
                          output=scratch/'independent-dag-screen.json')
    evidence = independent_dag_packets(run, collect_evidence=collect_evidence)
    stage.update(independent_evidence=evidence, independent_small_validation='waiting_predictions')
    if not evidence['missing_arms']:
        screen.score(run)
        report = official.read(run.output)
        stage.update(independent_small_validation='scored', independent_report=report, passed=report['passed'])


def archive_verified_predictions(args, stages):
    """Preserve the admitted predictions and the records that verify them."""
    from .edit_closure_statebench_qwen_resume import ARMS

    dialogue_stage = stages['dialogue']
    state_stage = stages['statebench']
    state = state_stage['independent_evidence']
    qwen = state_stage['verified_qwen']
    root = args.statebench_rescreen
    state_lock = read_checked_json(root/'freeze.json', state['lock'], 'The verified StateBench lock changed')
    dag = stages['dag']['independent_evidence']
    dag_lock = read_checked_json(args.dag_lock, dag['lock'], 'The verified DAG lock changed')
    files = {
        'dialogue/lock.json': (args.dialogue_lock, dialogue_stage['lock']),
        'dialogue/english.json': (args.english_replay, dialogue_stage['verified_predictions']['english']),
        'dialogue/sgd.json': (args.sgd_predictions, dialogue_stage['verified_predictions']['sgd']),
        'statebench/freeze.json': (root/'freeze.json', state['lock']),
        'statebench/roster.json': (root/'roster.json', state_lock['roster']),
        'statebench/routes.json': (root/'routes.json', state['routes']),
        'statebench/projected-cpu.json': (root/'projected-cpu.json', state['projection']),
        'statebench/qwen.json': (root/'qwen.json', qwen['packet']),
        'statebench/nfsm-inputs/nfsm.json': (root/'nfsm-inputs/nfsm.json', state['verified_nfsm']['packet']),
        'statebench/nfsm-inputs/preparation.json': (root/'nfsm-inputs/preparation.json',
                                                   state_stage['nfsm_preparation_sha256']),
        'dag/lock.json': (args.dag_lock, dag['lock']),
        'dag/roster.json': (args.dag_roster, dag_lock['roster']),
        'dag/fit.json': (args.dag_fit, dag_lock['fit']),
    }
    if 'confirmation' in stages['dag']:
        confirmation = stages['dag']['confirmation']
        for name in ('preregistration.json', 'verification.json'):
            files[f'dag/confirmation/{name}'] = (args.dag_confirmation/name, confirmation[name])
        files['dag/confirmation/pilot-report.json'] = (args.dag_pilot_report, confirmation['pilot_report'])
    for name, field in (('manifest.json', 'data'), ('tokens.npz', 'tokens')):
        files[f'statebench/nfsm-inputs/{name}'] = (root/'nfsm-inputs'/name, state['nfsm'][field])
    for name, stamp in state_lock['bundles'].items():
        files[f'statebench/bundles/{name}'] = (root/'bundles'/name, stamp)
    for folder, arm in ARMS:
        relative = Path('qwen.json.parts')/folder
        receipts = {'manifest.json': qwen['manifests'][arm], **qwen['batch_receipts'][arm]}
        for name, stamp in receipts.items():
            files[f'statebench/{relative/name}'] = (root/relative/name, stamp)
    for path in args.dag_predictions:
        arm = official.read(path)['arm']
        files[f'dag/predictions/{arm}.json'] = (path, dag['verified_packets'][arm])
        if arm in dag['trajectory_manifests']:
            parts = path.with_name(path.name+'.parts')
            receipts = {'manifest.json': dag['trajectory_manifests'][arm], **dag['trajectory_receipts'][arm]}
            for name, stamp in receipts.items():
                files[f'dag/predictions/{arm}.json.parts/{name}'] = (parts/name, stamp)

    with atomic_binary(args.evidence_archive, replace=False) as stream:
        with GzipFile(fileobj=stream, mode='wb', filename='', mtime=0) as zipped:
            with open_tar(fileobj=zipped, mode='w|') as archive:
                for name, (path, stamp) in sorted(files.items()):
                    payload = path.read_bytes()
                    if sha256(payload).hexdigest() != stamp:
                        raise ValueError(f'The verified prediction or source changed: {path}')
                    member = TarInfo(name)
                    member.size = len(payload)
                    archive.addfile(member, BytesIO(payload))
    return {'sha256': sha(args.evidence_archive), 'members': {name: stamp for name, (_, stamp) in sorted(files.items())}}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--evidence-archive', type=Path)
    cli.add_argument('--plan', type=Path, help='Replay-asset paths on the current server')
    cli.add_argument('--require-ready', action='store_true', help='Return a failure code until all independent gates pass')
    cli.add_argument('--dag-roster', type=Path)
    cli.add_argument('--dag-fit', type=Path)
    cli.add_argument('--dag-lock', type=Path)
    bundles = cli.add_mutually_exclusive_group()
    bundles.add_argument('--dag-expanded', type=Path)
    bundles.add_argument('--dag-confirmation', type=Path)
    cli.add_argument('--dag-pilot-report', type=Path)
    cli.add_argument('--dag-predictions', type=Path, nargs='+')
    cli.add_argument('--statebench-rescreen', type=Path)
    flags = ('dialogue_lock', 'english_replay', 'sgd_predictions', 'input', 'crosswoz', 'multiwoz', 'multiwoz21',
             'sgd', 'spoken_train_dev', 'spoken_test', 'weights', 'features')
    for flag in flags:
        cli.add_argument('--'+flag.replace('_', '-'), type=Path)
    args = cli.parse_args()
    supplied = [getattr(args, flag) is not None for flag in flags]
    if any(supplied) and not all(supplied):
        cli.error('Provide the dialogue lock, prediction packets, original intake inputs and frozen MPNet assets together')
    if args.plan is not None and args.dialogue_lock is None:
        cli.error('A replay-asset plan requires the dialogue lock')
    if (args.dag_confirmation is None) != (args.dag_pilot_report is None):
        cli.error('The DAG confirmation requires its original scored pilot report')
    dag_bundle = args.dag_expanded or args.dag_confirmation
    dag_evidence, original_roster = None, args.dag_roster
    if dag_bundle is not None:
        if any((args.dag_roster, args.dag_fit, args.dag_lock)):
            cli.error('Choose a DAG bundle or an explicit original DAG roster, fit and lock')
        from . import prepare_edit_closure_dag_expanded as expansion

        campaign = Path(__file__).resolve().parent/'results'/'edit_closure_blind_intake_20261126'
        if args.dag_confirmation is None:
            dag_evidence = expansion.verify(campaign, dag_bundle, live_sources=True)
        else:
            from . import prepare_edit_closure_dag_confirmation as confirmation

            dag_evidence = confirmation.verify(campaign, args.dag_pilot_report, dag_bundle)
        if dag_evidence != official.read(dag_bundle/'verification.json'):
            raise ValueError('The frozen DAG evidence changed')
        parent = expansion.parent_paths(campaign)
        original_roster = parent.roster
        args.dag_roster = dag_bundle/'roster.json'
        args.dag_fit = parent.fit
        args.dag_lock = dag_bundle/'lock.json'
    if (args.dag_fit or args.dag_lock or args.dag_predictions) and not (args.dag_roster and args.dag_fit and args.dag_lock):
        cli.error('Provide the DAG roster, fit and lock to verify independent prediction packets')
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix='editclosure-formal-preflight-') as directory:
        root = Path(directory)
        stages = {'dialogue': dialogue_acceptance(args), 'statebench': statebench(root), 'dag': dag_archive(root, original_roster)}
        state = stages['statebench']
        state.update(historical_raw_passed=state['passed'], passed=False, independent_rescreen={'stage': 'missing'})
        if args.statebench_rescreen is not None:
            add_statebench_rescreen(state, args.statebench_rescreen, root,
                                    collect_evidence=args.evidence_archive is not None)
        if args.dag_fit is not None:
            dag = stages['dag']
            if dag_evidence is not None:
                dag['original_independent_roster'] = dag['independent_roster']
                dag['independent_roster'] = {'sha256': dag_evidence['roster'], 'cases': dag_evidence['cases'],
                                             'horizons': dag['original_independent_roster']['horizons'],
                                             'excluded_ids': dag_evidence.get('excluded_ids', dag['original_independent_roster']['excluded_ids']),
                                             'groups': dag_evidence['group_sources']}
                if args.dag_confirmation is not None:
                    dag['confirmation'] = {'preregistration.json': dag_evidence['preregistration'],
                                           'verification.json': sha(dag_bundle/'verification.json'),
                                           'pilot_report': dag_evidence['pilot_report']}
            add_dag_screen(dag, args, root, collect_evidence=args.evidence_archive is not None)
    ready = dag_evidence is not None and all(r['passed'] for r in stages.values())
    report = {'source': sha(__file__), 'protocol': sha(dialogue.PROTOCOL), 'tasks': stages, 'full_suite_ready': ready}
    if ready and args.evidence_archive is not None:
        report['prediction_archive'] = archive_verified_predictions(args, stages)
    atomic_json(args.output, report)
    if args.require_ready and not ready:
        print('Formal launch withheld. See the independent acceptance report.', flush=True)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
