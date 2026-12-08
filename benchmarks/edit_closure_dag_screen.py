"""Lock, replay and score the independent small DAG screening matrix."""

from argparse import ArgumentParser
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch

from experiments import run as original
from experiments.data import apply_edit, context_text, edit_text, evaluate, sample_case
from experiments.integrity import completion, identity, read_checkpoint
from experiments.io import atomic_json, choose_device, read_frozen_run, sha, source_manifest
from experiments.quality import require_quality
from . import edit_closure_dag_acceptance as roster_tool
from . import edit_closure_dag_text as candidate
from .edit_closure_formal_preflight import HISTORY, extract_archives
from .results.edit_closure_blind_intake_20261126 import verify_dag_text as diagnostic


CANDIDATE = 'local_dag'
REFERENCES = (CANDIDATE, 'symbolic')


def read(path):
    return json.loads(path.read_bytes())


def check_original(root, fit):
    manifest, cfg, data, _ = read_frozen_run(root)
    seed, = cfg['seeds']
    if (fit['data'] != data['sha256'] or fit['seed'] != seed or fit['config'] != sha(root/'config.json')
            or fit['one_transition'] is not True or cfg['train']['horizon'] != 1):
        raise ValueError('The original checkpoint data or one-transition protocol changed')
    quality = cfg['quality_gate']
    if not quality['enabled'] or tuple(quality[k] for k in ('accuracy_min', 'exact_case_min', 'majority_gain_min',
                                                            'programs', 'replicates')) != (.95, .50, .15, 32, 4):
        raise ValueError('The original Qwen3 precision gate changed')
    require_quality(root, cfg, data, seed)
    encoder = completion(root, cfg, data, seed)['best_checkpoint_sha256']
    trained = {m: completion(root, cfg, data, seed, m) for m in cfg['methods']}
    for record in trained.values():
        if (record['encoder_sha256'], record['training_transitions'], record['query_supervision_events']) != (
                encoder, fit['fit']['transitions'], fit['fit']['query_labels']):
            raise ValueError('The trained control supervision or encoder changed')
    if (trained['preserve_align']['best_checkpoint_sha256'] != fit['fit']['matched_checkpoint']
            or any(record['teacher_identity'] != trained['preserve_align']['teacher_identity'] for record in trained.values())):
        raise ValueError('The matched archived comparator was replaced')
    models = {'encoder': encoder, **{m: r['best_checkpoint_sha256'] for m, r in trained.items()}}
    arms = [CANDIDATE, *cfg['methods'], *cfg['baselines']]
    return manifest, cfg, data, models, arms


def make_lock(args):
    frozen, hold = read(args.fit), read(args.roster)
    if (frozen['solver'] != sha(candidate.__file__) or frozen['source'] != sha(diagnostic.__file__)
            or hold['source'] != sha(roster_tool.__file__) or hold['formal'] != sha(roster_tool.FORMAL)):
        raise ValueError('The candidate or roster generator differs from its source')
    with TemporaryDirectory(prefix='editclosure-dag-screen-lock-') as tmp:
        scratch = Path(tmp)
        rebuilt = scratch/'roster.json'
        roster_tool.freeze(rebuilt)
        if sha(rebuilt) != sha(args.roster):
            raise ValueError('The independent roster changed')
        extract_archives(HISTORY/'gpu', scratch, ('encoders.tar.gz', 'dag.tar.gz'), 'refined')
        manifest, cfg, _, models, arms = check_original(scratch/'refined', frozen)
    if hold['protocol'] != cfg['protocol'] or hold['schedules'] != cfg['evaluation']['schedules']:
        raise ValueError('The independent runs must retain the original edit protocol and schedules')
    family = len(hold['entries'])*len(hold['horizons'])*(len(arms)-2)
    atomic_json(args.output, {'source': sha(__file__), 'scoring_source': sha(diagnostic.__file__),
                              'solver': sha(candidate.__file__), 'fit': sha(args.fit), 'roster': sha(args.roster),
                              'seed': frozen['seed'], 'arms': arms, 'models': models, 'family': family,
                              'neural_runtime': {'source': original.digest(manifest['source_sha256']),
                                                 'device': manifest['hardware']['gpu_name'],
                                                 'dtype': cfg['model']['hf_dtype']},
                              'horizons': hold['horizons'], 'alignment': 'identical raw initial context and edits per case'})


def inputs(args):
    lock = read(args.lock)
    expected = (sha(__file__), sha(diagnostic.__file__), sha(candidate.__file__), sha(args.fit), sha(args.roster))
    if tuple(lock[k] for k in ('source', 'scoring_source', 'solver', 'fit', 'roster')) != expected:
        raise ValueError('The raw DAG screening contract changed')
    return lock, read(args.fit), read(args.roster)


def restore(args, lock, fit):
    manifest, cfg, data, models, arms = check_original(args.original, fit)
    if models != lock['models'] or arms != lock['arms']:
        raise ValueError('The baseline checkpoints or registry differ from the independent lock')
    active_source = source_manifest()
    if active_source != manifest['source_sha256']:
        raise ValueError('The active neural baseline code differs from the archived source snapshot')
    device = choose_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device)
    if device.type == 'cuda' and device_name != lock['neural_runtime']['device']:
        raise ValueError('The neural baseline requires the original A100 device')
    seed = lock['seed']
    root = args.original/f'seed_{seed}'
    common = {'source_sha': original.digest(active_source), 'schema_version': manifest['schema_version']}
    core = original.make_core(cfg, seed, device, allow_download=False)
    read_checkpoint(root/'encoder'/'best.pt', identity(cfg, data['sha256'], seed, 'encoder', **common), core, trainable_only=True)
    core.freeze()
    updater = None
    if args.arm in original.METHODS:
        updater = original.StateUpdater(cfg['model'], core.meter).to(device).eval()
        read_checkpoint(root/args.arm/'best.pt', identity(cfg, data['sha256'], seed, 'updater', args.arm,
                                                          models['encoder'], **common), updater)
        updater.preserve = original.METHODS[args.arm][0]
    runtime = {'source': common['source_sha'], 'device': device_name, 'dtype': cfg['model']['hf_dtype'],
               'encoder': models['encoder'], 'updater': models.get(args.arm)}
    return core, updater, runtime


def benchmark_case(case, arm, core, updater):
    raw = case['initial_prompt']
    p, roots = candidate.parse_context(raw)
    if context_text(p, roots) != raw:
        raise ValueError('The baseline encoder would receive different program text')
    queries = random.Random(case['seed'])
    # The original evaluator samples the trajectory before drawing all-node queries.
    sample_case({'program': p.public(), 'id': case['program_id']}, queries, len(case['edit_prompts']), 'new_only', case['schedule'])
    if arm == 'cached_context':
        state, kind = core.start_context_cache(raw), 'cache'
    elif arm == 'fresh_direct':
        state, kind = raw, 'history'
    else:
        state, kind = core.encode([p], [roots]), 'state'
    out = [original.read_all(core, state, p.n, queries, kind)]
    for text in case['edit_prompts']:
        a, b = candidate.parse_edit(text)
        roots = apply_edit(roots, a, b)
        if updater is not None:
            state = original.apply_updater(updater, state, [{'index': a, 'new': b}], core.meter)
        elif arm == 'cached_context':
            state = core.append_context_cache(state, text)
        elif arm == 'fresh_direct':
            state = context_text(p, roots)
        elif arm == 'fresh_reencode':
            state = core.encode([p], [roots])
        elif arm != 'copy':
            raise ValueError(f'Unknown frozen baseline {arm}')
        out.append(original.read_all(core, state, p.n, queries, kind))
    return out


def case_key(case):
    return [case['program_id'], case['schedule']]


def reference_case(first, case):
    example = sample_case(first, random.Random(case['seed']), len(case['edit_prompts']), 'new_only', case['schedule'])
    p, x = example['program'], example['initial']
    edits = [(r['index'], r['new']) for r in example['edits']]
    if context_text(p, x) != case['initial_prompt'] or [edit_text(a, b) for a, b in edits] != case['edit_prompts']:
        raise ValueError('The frozen original generator no longer produces this raw trajectory')
    out = [evaluate(p, x)]
    for a, b in edits:
        x = apply_edit(x, a, b)
        out.append(evaluate(p, x))
    return out


def predict(args):
    lock, fit, roster = inputs(args)
    if args.arm not in lock['arms']:
        raise ValueError('The predicted arm was not locked')
    entries = {e['id']: e for rows in roster['entries'].values() for e in rows}
    core = updater = runtime = None
    if args.arm not in REFERENCES:
        if args.original is None:
            raise ValueError('A baseline replay needs the original verified checkpoint directory')
        core, updater, runtime = restore(args, lock, fit)
    rows = []
    with torch.no_grad():
        for i, case in enumerate(roster['cases'], 1):
            if args.arm == CANDIDATE:
                pred, _ = candidate.execute(case['initial_prompt'], case['edit_prompts'], fit['fit']['table'])
            elif args.arm == 'symbolic':
                pred = reference_case(entries[case['program_id']], case)
            else:
                pred = benchmark_case(case, args.arm, core, updater)
            rows.append({'key': case_key(case), 'input': original.digest(case),
                         'states': [''.join(map(str, state)) for state in pred]})
            if i % 20 == 0:
                print(args.arm, i, '/', len(roster['cases']), flush=True)
    packet = {'stage': 'independent_dag_predictions', 'arm': args.arm, 'lock': sha(args.lock), 'rows': rows}
    if runtime is not None:
        packet['runtime'] = runtime
    atomic_json(args.output, packet)


def verify_packet(packet, lock, seal):
    arm = packet['arm']
    if packet['stage'] != 'independent_dag_predictions' or packet['lock'] != seal or arm not in lock['arms']:
        raise ValueError('The DAG prediction packet differs from its independent lock')
    if arm in REFERENCES:
        if 'runtime' in packet:
            raise ValueError(f'Unexpected neural runtime for {arm}')
    else:
        expected = {**lock['neural_runtime'], 'encoder': lock['models']['encoder'], 'updater': lock['models'].get(arm)}
        if packet.get('runtime') != expected:
            raise ValueError(f'{arm} predictions require the frozen A100 runtime and checkpoints')


def score(args):
    lock, _, roster = inputs(args)
    seal = sha(args.lock)
    arms, paths = {}, {}
    for path in args.predictions:
        p = read(path)
        verify_packet(p, lock, seal)
        name = p['arm']
        if name in arms:
            raise ValueError('Repeated DAG prediction packet')
        arms[name], paths[name] = p['rows'], sha(path)
    if arms.keys() != set(lock['arms']):
        raise ValueError(f'Incomplete independent DAG controls: {sorted(set(lock["arms"])-arms.keys())}')
    entries = {e['id']: e for rows in roster['entries'].values() for e in rows}
    current, baseline = [], {m: [] for m in arms if m != CANDIDATE}
    for case, *rows in zip(roster['cases'], *(arms[m] for m in lock['arms']), strict=True):
        gold = [''.join(map(str, s)) for s in reference_case(entries[case['program_id']], case)]
        point = {}
        for m, row in zip(lock['arms'], rows, strict=True):
            states = row['states']
            if (row['key'] != case_key(case) or row['input'] != original.digest(case) or len(states) != len(gold)
                    or any(not isinstance(y, str) or set(y)-{'0', '1'} or len(y) != len(gold[0]) for y in states)):
                raise ValueError(f'Invalid independent prediction at {m}/{case_key(case)}')
            point[m] = [a == b for a, b in zip(states, gold, strict=True)]
        if not all(point['symbolic']):
            raise ValueError('Exact reference differs from the locked trajectory')
        pid, schedule = case_key(case)
        cell = case['group']
        current.append({'program_id': pid, 'schedule': schedule, 'cell': cell, 'whole_exact': all(point[CANDIDATE]),
                        'terminal_exact': {str(h): point[CANDIDATE][h] for h in lock['horizons']}})
        for m in baseline:
            baseline[m].extend({'program_id': pid, 'schedule': schedule, 'horizon': h, 'whole_state_exact': point[m][h]}
                               for h in lock['horizons'])
    cfg = {'evaluation': {'horizons': lock['horizons'], 'schedules': roster['schedules']}}
    checks = diagnostic.paired(current, {m: ({'method': m, 'records': r}, paths[m]) for m, r in baseline.items()}, cfg)
    if checks['family'] != lock['family']:
        raise ValueError('The predeclared paired family changed')
    passed = all(x['pp'][1] > 0 for x in checks['comparisons'])
    atomic_json(args.output, {'stage': 'independent_dag_screen', 'lock': seal, 'predictions': paths,
                              'cases': current, **checks, 'passed': passed})


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    for name in ('lock', 'predict', 'score'):
        mode = commands.add_parser(name)
        for path in ('roster', 'fit', 'output'):
            mode.add_argument('--'+path, type=Path, required=True)
        if name != 'lock':
            mode.add_argument('--lock', type=Path, required=True)
    commands.choices['predict'].add_argument('--arm', required=True)
    commands.choices['predict'].add_argument('--original', type=Path)
    commands.choices['predict'].add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    commands.choices['score'].add_argument('--predictions', type=Path, nargs='+', required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    {'lock': make_lock, 'predict': predict, 'score': score}[args.action](args)


if __name__ == '__main__':
    main()
