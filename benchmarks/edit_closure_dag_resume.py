"""Resume one frozen neural DAG control at trajectory boundaries."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.io import atomic_json, read_frozen_run, sha, versions
from . import edit_closure_dag_screen as screen


# The first expanded DAG controls were produced by this unchanged stock replay.
STOCK_RUNNER = '95af758d514d75bb18a5f0e81d7c8c6bfd51ef5599af1f9dab1e7ac94985806a'
REENCODE_RUNNER = '5de0c02ad9b8f4faaf169fca586cd0c3363dfa3d10e5c1f4c3e62c361988b5d8'


def reuse_evidence(audit, lock, seal, runtime, recorded, original=None):
    from . import audit_edit_closure_dag_encoding_reuse as proof

    if (audit['stage'] != 'archived_dag_encoding_reuse_parity' or audit['source'] != sha(proof.__file__)
            or audit['reuse'] != sha(proof.reuse.__file__) or audit['lock'] != seal
            or audit['arm'] != proof.ARM or audit['runtime'] != runtime or audit['versions'] != recorded):
        raise ValueError('Encoding reuse requires parity on the same frozen A100 baseline')
    cases = audit['cases']
    if [(row['group'], row['key'][1]) for row in cases] != list(proof.GROUPS):
        raise ValueError('Encoding reuse parity omitted a declared archived trajectory')
    for row in cases:
        length = len(row['encoding_tensors'])
        if (not length or len(row['terminal_vectors']) != length or row['terminal_vectors'] != row['archive_vectors']
                or row['matching_archived_vectors'] != length):
            raise ValueError('Encoding reuse parity changed an archived prediction')
    counts, meters = audit['counts'], audit['meters']
    if (counts['hits'] <= 0 or counts['hits']+counts['physical_encodes'] != sum(len(r['encoding_tensors']) for r in cases)
            or any(meters['original'][k] != meters['reused'][k]
                   for k in ('read_calls', 'read_sequences', 'read_state_queries'))):
        raise ValueError('Encoding reuse parity changed the locked query budget')
    if original is not None:
        _, config, data, _ = read_frozen_run(original)
        for row in cases:
            pid, schedule = row['key']
            group = row['group']
            entry = data['splits'][group][0]
            shard = original/f"seed_{lock['seed']}"/'evaluation'/f'{proof.ARM}_shards'/f'{group}_{pid}_{schedule}.json'
            archived = screen.read(shard)
            program = screen.original.Program.from_dict(entry['program'])
            seed = screen.original.evaluation_case_seed(config, entry, schedule)
            case = {'program_id': pid, 'seed': seed, 'schedule': schedule,
                    'initial_prompt': proof.context_text(program, archived['initial_inputs']),
                    'edit_prompts': [proof.edit_text(e['index'], e['new']) for e in archived['public_edits']]}
            if (pid != entry['id'] or archived['seed_case'] != seed or row['archive'] != sha(shard)
                    or row['archive_vectors'] != archived['prediction_trace'] or row['input'] != screen.original.digest(case)):
                raise ValueError('Encoding reuse parity binds different archived contexts')
    return {'mode': 'exact_encoding_reuse', 'parity': audit}


def evidence_identity(arm, lock, seal, runtime, recorded, cuda, runner, execution=None):
    identity = {'arm': arm, 'lock': seal, 'runtime': runtime, 'versions': recorded, 'cuda': cuda, 'runner': runner}
    active = sha(__file__)
    if runner not in (STOCK_RUNNER, REENCODE_RUNNER, active):
        raise ValueError('Unknown DAG prediction runner')
    if execution is not None:
        if not isinstance(execution, dict):
            raise ValueError('Invalid DAG execution evidence')
        if execution.get('mode') == 'shape_preserving_direct':
            from . import edit_closure_dag_direct_replay as direct

            if arm != 'fresh_direct' or runner != active or execution.get('replay') != sha(direct.__file__):
                raise ValueError('Direct regrouping requires the original fresh-direct arm and replay')
            identity['execution'] = direct.evidence(execution['parity'], lock, runtime, recorded, cuda)
        elif arm == 'fresh_reencode' and runner != STOCK_RUNNER and execution.get('mode') == 'exact_encoding_reuse':
            identity['execution'] = reuse_evidence(execution['parity'], lock, seal, runtime, recorded)
        else:
            raise ValueError('Only exact fresh-reencode evaluation can reuse encodings')
    return identity


def publish(path, payload):
    try:
        atomic_json(path, payload)
    except FileExistsError:
        if screen.read(path) != payload:
            raise ValueError(f'Existing DAG checkpoint disagrees with the replay: {path}') from None


def resume_rows(parts, identity, cases, evaluate=None):
    manifest = {'version': 1, **identity}
    manifest_file = parts/'manifest.json'
    if evaluate is None:
        if not manifest_file.is_file() or screen.read(manifest_file) != manifest:
            raise ValueError(f'Missing or mismatched DAG trajectory manifest: {manifest_file}')
    else:
        publish(manifest_file, manifest)
    paths = [parts/f'{index:05d}.json' for index in range(len(cases))]
    if set(parts.glob('[0-9]*.json')) - set(paths):
        raise ValueError(f'Unexpected DAG trajectory checkpoint in {parts}')

    rows = []
    reused = 0
    for index, (path, case) in enumerate(zip(paths, cases, strict=True), 1):
        key = screen.case_key(case)
        input_digest = screen.original.digest(case)
        program, _ = screen.candidate.parse_context(case['initial_prompt'])
        if path.exists():
            shard = screen.read(path)
            stored = shard.get('row') if isinstance(shard, dict) else None
            if not isinstance(stored, dict):
                raise ValueError(f'Invalid DAG trajectory checkpoint at {path}')
            states = stored.get('states')
            reused += 1
        elif evaluate is None:
            raise ValueError(f'Missing DAG trajectory receipt: {path}')
        else:
            predicted = evaluate(case)
            states = [''.join(map(str, state)) for state in predicted]
            shard = None

        if (not isinstance(states, list) or len(states) != len(case['edit_prompts'])+1
                or any(not isinstance(state, str) or len(state) != program.n or set(state)-{'0', '1'}
                       for state in states)):
            raise ValueError(f'Invalid DAG trajectory checkpoint at {path}')
        row = {'key': key, 'input': input_digest, 'states': states}
        checkpoint = {'row': row, 'digest': screen.original.digest({'manifest': manifest, 'row': row})}
        if shard is None:
            publish(path, checkpoint)
        elif shard != checkpoint:
            raise ValueError(f'DAG trajectory checkpoint differs from the locked input or digest: {path}')
        rows.append(row)
        if evaluate is not None and (index % 20 == 0 or index == len(cases)):
            print(identity['arm'], index, '/', len(cases), f'({reused} reused)', flush=True)
    return rows


def checked_output(path, packet, lock, seal, cases):
    """Check that the final neural response is the completed frozen trajectory run."""
    screen.verify_packet(packet, lock, seal)
    arm = packet['arm']
    if arm in screen.REFERENCES:
        raise ValueError('Deterministic DAG references do not have neural trajectory receipts')
    parts = path.with_name(path.name+'.parts')
    file = parts/'manifest.json'
    if not file.is_file():
        raise ValueError(f'Missing completed DAG trajectory manifest: {file}')
    manifest = screen.read(file)
    recorded, cuda = manifest.get('versions'), manifest.get('cuda')
    if (not isinstance(recorded, dict) or not isinstance(cuda, str) or not cuda
            or any(not recorded.get(k) for k in ('python', 'torch', 'numpy', 'transformers'))):
        raise ValueError(f'Incomplete DAG runtime for {arm}')
    identity = evidence_identity(arm, lock, seal, packet['runtime'], recorded, cuda,
                                 manifest.get('runner'), manifest.get('execution'))
    if resume_rows(parts, identity, cases) != packet['rows']:
        raise ValueError(f'The final {arm} predictions differ from their verified trajectories')
    return sha(file)


def predict(args):
    lock, fit, roster = screen.inputs(args)
    if args.arm in screen.REFERENCES or args.arm not in lock['arms']:
        raise ValueError('The resumable predictor needs a locked neural DAG control')
    core, updater, runtime = screen.restore(args, lock, fit)
    seal = sha(args.lock)
    packet = {'stage': 'independent_dag_predictions', 'arm': args.arm, 'lock': seal,
              'rows': [], 'runtime': runtime}
    screen.verify_packet(packet, lock, seal)
    parts = args.output.with_name(args.output.name+'.parts')
    recorded = versions()
    manifest_path = parts/'manifest.json'
    stamp = screen.read(manifest_path)['runner'] if manifest_path.is_file() else sha(__file__)
    execution = None
    reuse_path = getattr(args, 'encoding_reuse_audit', None)
    direct_path = getattr(args, 'direct_regrouping_audit', None)
    if reuse_path is not None:
        execution = reuse_evidence(screen.read(reuse_path), lock, seal, runtime, recorded, args.original)
    elif direct_path is not None:
        from . import edit_closure_dag_direct_replay as direct

        execution = direct.evidence(screen.read(direct_path), lock, runtime, recorded, torch.version.cuda, args.original)
    identity = evidence_identity(args.arm, lock, seal, runtime, recorded, torch.version.cuda, stamp, execution)
    if reuse_path is not None:
        from .edit_closure_dag_encoding_reuse import ExactEncodingReuse

        core = ExactEncodingReuse(core)

    def evaluate(case):
        if execution is None:
            return screen.benchmark_case(case, args.arm, core, updater)
        before = core.meter.counts['read_state_queries']
        prediction = screen.benchmark_case(case, args.arm, core, updater)
        if core.meter.counts['read_state_queries']-before != sum(map(len, prediction)):
            raise ValueError('Encoding reuse changed the trajectory query count')
        return prediction

    with torch.no_grad():
        if direct_path is not None:
            evaluate = direct.DirectReplay(core, roster['cases'])
        packet['rows'] = resume_rows(parts, identity, roster['cases'], evaluate)
    publish(args.output, packet)
    if reuse_path is not None:
        print(f'Exact encoding reuse: {core.hits} cached, {core.misses} physical encodes, '
              f'{core.peak_contexts} peak cached contexts', flush=True)
    elif direct_path is not None:
        print(f'Direct query replay: {evaluate.logical_batches} logical batches, {evaluate.physical_batches} '
              f'physical batches, {evaluate.check_batches} parity batches', flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('roster', 'fit', 'lock', 'original', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--arm', required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--encoding-reuse-audit', type=Path)
    modes.add_argument('--direct-regrouping-audit', type=Path)
    cli.set_defaults(device='cuda')
    torch.set_num_threads(2)
    predict(cli.parse_args())


if __name__ == '__main__':
    main()
