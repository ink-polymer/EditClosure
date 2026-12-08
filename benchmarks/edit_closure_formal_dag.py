"""Launch and verify the original five-seed DAG matrix after EditClosure admission."""

from argparse import ArgumentParser, REMAINDER
from hashlib import file_digest, sha256
import json
from os import environ, pathsep
from pathlib import Path
from subprocess import CalledProcessError, run
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.audit import read_audited_evaluations
from experiments.io import atomic_binary, atomic_json, read_frozen_run, seed_lock, sha, sync_parent, versions


CONFIG = Path(__file__).resolve().parents[1]/'experiments/configs/formal.json'
GPU = 'NVIDIA A100-PCIE-40GB'
GROUPS = ('id', 'structure', 'size', 'joint')
HERE = Path(__file__).resolve().parent
CLOSED_SOURCES = {'source': HERE/'edit_closure_formal_dag_report.py', 'solver': HERE/'edit_closure_dag_text.py',
                  'fit_source': HERE/'results/edit_closure_blind_intake_20261126/verify_dag_text.py'}
DIRECT = 'fresh_direct'
FOUNDATION_SEED = 17
FOUNDATION_MANIFEST = 'c5d4c077109cf331795ccba4fd9496edc1a4902df4a648b4b84be7091546643a'
FOUNDATION_COMPLETION = '1a24a817ddd94c41bdef294f7c10a00e06567bb034ddad91c4a73ad681c71899'
BASE_RECEIPT = HERE/'results/edit_closure_blind_intake_20261126/frozen-qwen-cpu/base-model.json'


def run_config():
    config = json.loads(CONFIG.read_bytes())
    if DIRECT not in config['baselines']:
        config['baselines'].append(DIRECT)
    return config


def contract():
    config = run_config()
    encoded = (json.dumps(config, indent=2, allow_nan=False)+'\n').encode()
    methods = config['methods'] + config['baselines']
    cases = {group: config['data']['test_programs'] for group in GROUPS}
    schedule = config['evaluation']['schedules']
    horizons = config['evaluation']['horizons']
    records = sum(cases.values()) * len(schedule) * len(horizons)
    return {'config_sha256': sha256(encoded).hexdigest(), 'original_config_sha256': sha(CONFIG),
            'seeds': config['seeds'], 'methods': methods,
            'programs_per_group': cases, 'schedules': schedule, 'horizons': horizons,
            'records_per_seed_and_method': records,
            'total_records': len(config['seeds'])*len(methods)*records,
            'closed_comparison_sources': {name: sha(path) for name, path in CLOSED_SOURCES.items()}}


def same_workload(recorded, current):
    """Compare input-only timing contracts across revisions of the scoring code."""
    return ({k: v for k, v in recorded.items() if k != 'closed_comparison_sources'}
            == {k: v for k, v in current.items() if k != 'closed_comparison_sources'})


def cover(contract, files):
    """Require every original seed, method, group, schedule and horizon."""
    expected = {f'seed_{seed}/evaluation/{method}.json'
                for seed in contract['seeds'] for method in contract['methods']}
    if expected != files.keys():
        raise ValueError(f'Wrong formal DAG seed/method coverage. Missing {sorted(expected - files.keys())}, '
                         f'unexpected {sorted(files.keys() - expected)}')
    groups = contract['programs_per_group']
    per_program = {(schedule, horizon) for schedule in contract['schedules'] for horizon in contract['horizons']}
    reference = None
    for path, (document, _) in sorted(files.items()):
        if path != f'seed_{document["seed"]}/evaluation/{document["method"]}.json':
            raise ValueError(f'Wrong formal DAG evaluation identity at {path}')
        if len(document['records']) != contract['records_per_seed_and_method']:
            raise ValueError(f'Wrong formal DAG record count at {path}')
        programs = {group: {} for group in groups}
        for row in document['records']:
            keys = programs[row['cell']].setdefault(row['program_id'], set())
            key = row['schedule'], row['horizon']
            if key in keys:
                raise ValueError(f'Duplicate formal DAG schedule/horizon at {path}')
            keys.add(key)
        if any(len(programs[group]) != count or any(keys != per_program for keys in programs[group].values())
               for group, count in groups.items()):
            raise ValueError(f'Incomplete formal DAG program coverage at {path}')
        if reference is None:
            reference = programs
        elif programs != reference:
            raise ValueError(f'Unpaired formal DAG programs at {path}')
    return {path: digest for path, (_, digest) in sorted(files.items())}


def audited_run(root):
    matrix = contract()
    if sha(root/'config.json') != matrix['config_sha256']:
        raise ValueError('Full DAG results must use the original formal configuration with fresh_direct')
    manifest = json.loads((root/'manifest.json').read_bytes())
    if manifest.get('hardware', {}).get('gpu_name') != GPU or not manifest['device'].startswith('cuda'):
        raise ValueError(f'Full DAG results must use the original {GPU}')
    audit, config, files = read_audited_evaluations(root)
    if not audit['complete'] or not audit['strict_one_transition'] or not audit['pretrained_weights_exercised']:
        raise ValueError(f'The original DAG matrix is incomplete: {audit["missing"]}')
    report = {'stage': 'audited_formal_dag', 'matrix': matrix, 'manifest_sha256': sha(root/'manifest.json'),
              'evaluation_sha256': cover(matrix, files), 'matched_training': audit['matched_main_comparisons']}
    return report, config, files


def check(root):
    return audited_run(root)[0]


def analysis_receipt(root, report):
    payload = (root/'analysis/summary.json').read_bytes()
    data = json.loads(payload)
    if not data['evidence_audit_complete'] or data['input_files'] != report['evaluation_sha256']:
        raise ValueError('The formal DAG analysis did not use the audited matrix')
    return {**report, 'summary_sha256': sha256(payload).hexdigest()}


def paired_receipt(folder, report):
    payload = (folder/'comparisons.json').read_bytes()
    table = json.loads(payload)
    sources = report['matrix']['closed_comparison_sources']
    if (table['stage'] != 'formal_paired' or table['evaluation_sha256'] != report['evaluation_sha256']
            or table['config_sha256'] != report['matrix']['config_sha256']
            or any(table[k] != value for k, value in sources.items())
            or table['candidate_trace_sha256'] != sha(folder/'candidate.jsonl.gz')
            or table['csv_sha256'] != sha(folder/'comparisons.csv')):
        raise ValueError('The closed-update table differs from the admitted formal DAG evidence')
    return {**report, 'paired_comparison_sha256': sha256(payload).hexdigest()}


def launch(output, options):
    if options[:1] == ['--']:
        options = options[1:]
    with TemporaryDirectory(prefix='editclosure-formal-admission-') as tmp:
        receipt = Path(tmp)/'admission.json'
        evidence = Path(tmp)/'independent-predictions.tar.gz'
        run([sys.executable, '-m', 'benchmarks.edit_closure_formal_preflight', *options,
             '--output', str(receipt), '--evidence-archive', str(evidence), '--require-ready'], check=True)
        admission = json.loads(receipt.read_bytes())
        if admission['full_suite_ready'] is not True or admission['tasks']['dag']['formal_contract'] != contract():
            raise ValueError('The independent acceptance receipt did not admit the original formal DAG matrix')

        import torch
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != GPU:
            raise ValueError(f'Expose one {GPU} to run the original formal DAG matrix')
        output.mkdir(parents=True, exist_ok=True)
        with seed_lock(output/'.formal-dag.lock'):
            execute_admitted(output, admission, evidence)


def run_matrix(config_path, root, seeds):
    command = [sys.executable, '-m', 'experiments.run', '--config', str(config_path),
               '--device', 'cuda']
    if not root.exists():
        # Publish the run directory only after its frozen inputs have committed.
        # A killed preparation can leave a staging directory, never a partial run.
        with TemporaryDirectory(prefix='run_dag_prepare_', dir=root.parent) as temporary:
            prepared = Path(temporary)/'dag'
            run([*command, '--output', str(prepared), '--stage', 'prepare'], check=True)
            if not (prepared/'manifest.json').is_file():
                raise ValueError('DAG preparation did not commit its frozen inputs')
            prepared.rename(root)
            sync_parent(root)
    command.extend(('--output', str(root)))
    resume = ['--resume'] if (root/'manifest.json').exists() else []
    run([*command, '--stage', 'preflight', *resume], check=True)
    command.append('--resume')
    # Screen every seed before any of the long baseline trajectories.
    for seed in seeds:
        run([*command, '--stage', 'encoder', '--seed', str(seed)], check=True)
        run([*command, '--stage', 'quality', '--seed', str(seed)], check=True)
    run([*command, '--stage', 'updater'], check=True)
    run([*command, '--stage', 'evaluate'], check=True)


def audit_foundation(archive, output):
    """Measure the archived formal seed on its original ID-only gate."""
    import torch
    from huggingface_hub import hf_hub_download
    from .edit_closure_formal_preflight import extract_archives

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != GPU:
        raise ValueError(f'Expose one {GPU} to check the archived formal encoder')
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix='editclosure-foundation-audit-') as temporary:
        scratch = Path(temporary)
        extract_archives(archive, scratch, ('encoders.tar.gz',), 'foundation')
        root = scratch/'foundation'
        encoder = root/f'seed_{FOUNDATION_SEED}/encoder'
        if (sha(root/'manifest.json') != FOUNDATION_MANIFEST
                or sha(encoder/'complete.json') != FOUNDATION_COMPLETION):
            raise ValueError('The original formal seed archive changed')
        manifest, config, data, _ = read_frozen_run(root)
        fields = ('data_seed', 'data', 'protocol', 'model', 'train', 'quality_gate', 'seeds')
        formal = run_config()
        if any(config[name] != formal[name] for name in fields):
            raise ValueError('The archived encoder differs from the original formal training settings')
        if torch.version.cuda != manifest['hardware']['cuda_version']:
            raise ValueError('The CUDA runtime differs from the archived formal encoder')
        base = json.loads(BASE_RECEIPT.read_bytes())
        model = config['model']
        if (model['hf_model'], model['hf_revision']) != (base['model'], base['revision']):
            raise ValueError('The archived encoder uses a different Qwen3 revision')
        weights = Path(hf_hub_download(base['model'], 'model.safetensors', revision=base['revision'],
                                      local_files_only=True))
        with weights.open('rb') as stream:
            if weights.stat().st_size != base['bytes'] or file_digest(stream, 'sha256').hexdigest() != base['sha256']:
                raise ValueError('The cached Qwen3 weights differ from the archived backbone')
        source = scratch/'source'
        with ZipFile(root/'source_snapshot.zip') as snapshot:
            snapshot.extractall(source)
        pythonpath = pathsep.join(filter(None, (str(source), environ.get('PYTHONPATH'))))
        result = run([sys.executable, '-m', 'experiments.run', '--config', str(root/'config.json'),
                      '--output', str(root), '--device', 'cuda', '--stage', 'quality',
                      '--seed', str(FOUNDATION_SEED), '--resume'], cwd=source,
                     env={**environ, 'PYTHONPATH': pythonpath,
                          'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
        receipt = encoder/'initial_validation_quality.json'
        if result.returncode not in (0, 1) or not receipt.is_file():
            result.check_returncode()
            raise ValueError('The archived encoder did not produce a quality receipt')
        quality = json.loads(receipt.read_bytes())
        if quality['passed'] is not (result.returncode == 0):
            raise ValueError('The archived encoder exit and quality receipt disagree')
        atomic_json(output, {'stage': 'archived_formal_foundation_quality', 'source': sha(__file__),
                            'seed': FOUNDATION_SEED, 'device': GPU, 'runtime': versions(),
                            'cuda': torch.version.cuda, 'formal_config_sha256': sha(CONFIG),
                            'archive_manifest_sha256': FOUNDATION_MANIFEST,
                            'archive_completion_sha256': FOUNDATION_COMPLETION,
                            'data_sha256': data['sha256'], 'base_sha256': base['sha256'],
                            'quality_sha256': sha(receipt), 'quality': quality})
        print({k: quality[k] for k in ('accuracy', 'exact_case_accuracy', 'majority_label_reference_accuracy', 'passed')},
              flush=True)
    return result.returncode


def store_admitted_predictions(source, destination, admission):
    stamp = admission['prediction_archive']['sha256']
    if destination.exists():
        if sha(destination) != stamp:
            raise ValueError('The retained independent prediction archive changed')
        return
    contents = source.read_bytes()
    if sha256(contents).hexdigest() != stamp:
        raise ValueError('The verified independent prediction archive changed')
    with atomic_binary(destination, replace=False) as stream:
        stream.write(contents)


def execute_admitted(output, admission, evidence):
    from .edit_closure_formal_suite_report import write as write_suite

    root = output/'dag'
    paired = output/'dag-paired'
    path = output/'admission.json'
    prediction_archive = output/'independent-predictions.tar.gz'
    config_path = output/'dag-config.json'
    report_path = output/'dag-audit.json'
    matrix = contract()
    if admission['tasks']['dag']['formal_contract'] != matrix:
        raise ValueError('The formal DAG matrix changed after independent acceptance')
    if path.exists():
        if json.loads(path.read_bytes()) != admission:
            raise ValueError('The independent acceptance evidence has changed since this formal launch')
    else:
        if root.exists() or report_path.exists() or paired.exists():
            raise ValueError('Existing DAG outputs have no formal admission record')
    store_admitted_predictions(evidence, prediction_archive, admission)
    if not path.exists():
        atomic_json(path, admission)
    if not config_path.exists():
        atomic_json(config_path, run_config())
    if sha(config_path) != matrix['config_sha256']:
        raise ValueError('The staged formal DAG configuration differs from the admitted matrix')
    if report_path.exists():
        complete = paired_receipt(paired, analysis_receipt(root, check(root)))
        if complete != json.loads(report_path.read_bytes()):
            raise ValueError('The completed formal DAG matrix has changed')
        write_suite(output, admission, complete)
        return
    run_matrix(config_path, root, matrix['seeds'])
    report, config, files = audited_run(root)
    if report['matrix'] != admission['tasks']['dag']['formal_contract']:
        raise ValueError('The formal DAG matrix changed after independent acceptance')
    if not paired.exists():
        from .edit_closure_formal_dag_report import write
        write(root, paired, config, files, 'formal_paired')
    del files
    report = paired_receipt(paired, report)
    run([sys.executable, '-m', 'experiments.analyze', str(root)], check=True)
    complete = analysis_receipt(root, report)
    atomic_json(report_path, complete)
    write_suite(output, admission, complete)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    verify = commands.add_parser('verify')
    verify.add_argument('root', type=Path)
    verify.add_argument('--output', type=Path, required=True)
    foundation = commands.add_parser('audit-foundation')
    foundation.add_argument('--archive', type=Path, required=True)
    foundation.add_argument('--output', type=Path, required=True)
    start = commands.add_parser('launch')
    start.add_argument('output', type=Path)
    start.add_argument('preflight_options', nargs=REMAINDER)
    args = parser.parse_args()
    if args.action == 'verify':
        atomic_json(args.output, check(args.root))
    elif args.action == 'audit-foundation':
        return audit_foundation(args.archive, args.output)
    else:
        try:
            launch(args.output, args.preflight_options)
        except CalledProcessError as failure:
            return failure.returncode


if __name__ == '__main__':
    raise SystemExit(main())
