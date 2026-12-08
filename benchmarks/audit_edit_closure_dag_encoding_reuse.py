"""Audit exact encoder reuse on locked DAG inputs and perform archived parity checks."""

from argparse import ArgumentParser
from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from experiments.audit import read_audited_evaluations
from experiments.data import apply_edit, context_text, edit_text
from experiments.io import atomic_json, sha, versions
from . import edit_closure_dag_encoding_reuse as reuse
from . import edit_closure_dag_screen as screen


ARM = 'fresh_reencode'
GROUPS = (('id', 'overwrite'), ('size', 'no_op'))


def workload(args):
    lock, _, roster = screen.inputs(args)
    old = screen.read(args.workload)
    seal = sha(args.lock)
    if old['lock'] != seal or old['roster'] != sha(args.roster) or old['config'] != sha(args.original/'config.json'):
        raise ValueError('The original DAG workload and its lock differ')
    receipt, config, evaluations = read_audited_evaluations(args.original)
    (packet, digest), = [row for row in evaluations.values() if row[0]['method'] == ARM]
    if not receipt['complete'] or digest != old['archived_costs'][ARM]:
        raise ValueError('The original neural timing evidence changed')
    panels = defaultdict(list)
    for record in packet['costs']:
        panels[record['cell'], record['schedule']].append(record)
    prior = {tuple(r['key']): r for r in old['trajectories']}
    seen, visits, counts = OrderedDict(), set(), Counter()
    rows = []
    for case in roster['cases']:
        key = screen.case_key(case)
        archived = prior.pop(tuple(key))
        if archived['input'] != screen.original.digest(case):
            raise ValueError('The cached contexts must follow the locked raw input order')
        program, roots = screen.candidate.parse_context(case['initial_prompt'])
        text = context_text(program, roots)
        if text != case['initial_prompt']:
            raise ValueError('The reconstructed context differs from the original encoder input')
        texts = [text]
        for instruction in case['edit_prompts']:
            roots = apply_edit(roots, *screen.candidate.parse_edit(instruction))
            texts.append(context_text(program, roots))
        hits = []
        for text in texts:
            visits.add(text)
            hits.append(text in seen)
            seen[text] = None
            seen.move_to_end(text)
            if len(seen) > reuse.MAX_CONTEXTS:
                seen.popitem(last=False)
            counts['peak_retained_contexts'] = max(counts['peak_retained_contexts'], len(seen))
        batches = 2*ceil(program.n/config['model']['encode_query_batch'])
        expected = archived['meters'][ARM]
        calls = expected['encode_rule_node_calls']+expected['encode_value_node_calls']
        if calls != len(texts)*batches:
            raise ValueError('The context visits disagree with the original batched encoder count')
        estimates = []
        for r in panels[case['group'], case['schedule']]:
            meter = r['meter']
            old_calls = meter['encode_rule_node_calls']+meter['encode_value_node_calls']
            old_per_step = old_calls/(r['updates']+1)
            # Keep the full startup cost even on an initialization cache hit.
            estimates.append(r['encode_and_initial_query_seconds']+
                r['update_seconds']*(hits[1:].count(False)*batches)/(r['updates']*old_per_step)+
                r['query_seconds']*len(case['edit_prompts'])/r['updates'])
        measured = {'contexts': len(texts), 'reuse_hits': hits.count(True), 'physical_context_encodes': hits.count(False),
                    'original_encoder_calls': calls, 'remaining_encoder_calls': hits.count(False)*batches,
                    'retained_query_calls': expected['read_calls'], 'refreshed_time_estimate_s': median(estimates)}
        counts.update(measured)
        rows.append({'key': key, 'group': case['group'], 'input': archived['input'],
                     'initialization_hit': hits[0], **measured})
    if prior or len(rows) != len(roster['cases']):
        raise ValueError('The encoding reuse audit did not cover the full frozen roster')
    unoptimized = sum(v['call_scaled_seconds'] for v in old['estimates'].values())
    prior_arm = old['estimates'][ARM]['call_scaled_seconds']
    atomic_json(args.output, {'stage': 'dag_encoding_reuse_input_only', 'source': sha(__file__), 'reuse': sha(reuse.__file__),
        'lock': seal, 'archived_timing': sha(args.workload), 'archived_arm': digest, 'arm': ARM,
        'capacity': reuse.MAX_CONTEXTS, 'distinct_contexts': len(visits), 'totals': counts,
        'previous_total_inference_estimate_s': unoptimized, 'previous_fresh_reencode_estimate_s': prior_arm,
        'reused_total_inference_estimate_s': unoptimized-prior_arm+counts['refreshed_time_estimate_s'],
        'frozen_device': lock['neural_runtime']['device'], 'trajectories': rows})


class Trace:
    def __init__(self, core):
        self.core = core
        self.tensors = []

    def __getattr__(self, name):
        return getattr(self.core, name)

    def encode(self, *args):
        result = self.core.encode(*args)
        data = result.detach().cpu().contiguous().view(torch.uint8).numpy()
        self.tensors.append(sha256(data).hexdigest())
        return result


def parity(args):
    lock, fit, _ = screen.inputs(args)
    context = SimpleNamespace(original=args.original, device=args.device, arm=ARM)
    core, updater, runtime = screen.restore(context, lock, fit)
    if updater is not None:
        raise ValueError('A trainable transition cannot reuse frozen full-context encodings')
    _, config, data, _, _ = screen.check_original(args.original, fit)
    cached = reuse.ExactEncodingReuse(core)
    baseline_meter, reused_meter = Counter(), Counter()
    rows = []
    for group, schedule in GROUPS:
        entry = data['splits'][group][0]
        ident = entry['id']
        seed = screen.original.evaluation_case_seed(config, entry, schedule)
        path = args.original/f"seed_{lock['seed']}"/'evaluation'/f'{ARM}_shards'/f'{group}_{ident}_{schedule}.json'
        archived = screen.read(path)
        if archived['program_id'] != ident or archived['seed_case'] != seed:
            raise ValueError('The archived parity input changed')
        program = screen.original.Program.from_dict(entry['program'])
        case = {'program_id': ident, 'seed': seed, 'schedule': schedule,
                'initial_prompt': context_text(program, archived['initial_inputs']),
                'edit_prompts': [edit_text(r['index'], r['new']) for r in archived['public_edits']]}
        record = {'key': screen.case_key(case), 'group': group, 'input': screen.original.digest(case), 'archive': sha(path)}
        traces = {}
        for label, encoder, meter in (('original', core, baseline_meter), ('reused', cached, reused_meter)):
            trace = Trace(encoder)
            before = core.meter.counts.copy()
            if core.device.type == 'cuda':
                torch.cuda.synchronize(core.device)
            started = perf_counter()
            with torch.no_grad():
                predictions = screen.benchmark_case(case, ARM, trace, None)
            if core.device.type == 'cuda':
                torch.cuda.synchronize(core.device)
            elapsed = perf_counter()-started
            meter.update(core.meter.counts-before)
            states = [''.join(map(str, s)) for s in predictions]
            traces[label] = (trace.tensors, states)
            record[label+'_seconds'] = elapsed
        if traces['original'] != traces['reused']:
            raise ValueError(f'Encoding reuse changed a full state tensor or output at {group}/{ident}/{schedule}')
        trace, states = traces['reused']
        record.update({'encoding_tensors': trace, 'terminal_vectors': states, 'archive_vectors': archived['prediction_trace'],
                       'matching_archived_vectors': sum(a == b for a, b in zip(states, archived['prediction_trace'], strict=True))})
        rows.append(record)
        print('Archived parity', group, schedule, len(trace), 'encodings', flush=True)
    if (cached.hits == 0 or any(baseline_meter[k] != reused_meter[k] for k in ('read_calls', 'read_sequences', 'read_state_queries'))
            or cached.misses+cached.hits != sum(len(r['encoding_tensors']) for r in rows)):
        raise ValueError('The parity audit did not exercise the complete original query budget and reuse path')
    atomic_json(args.output, {'stage': 'archived_dag_encoding_reuse_parity', 'source': sha(__file__), 'reuse': sha(reuse.__file__),
        'lock': sha(args.lock), 'arm': ARM, 'runtime': runtime, 'versions': versions(), 'threads': args.threads,
        'counts': {'hits': cached.hits, 'physical_encodes': cached.misses, 'peak_contexts': cached.peak_contexts},
        'meters': {'original': baseline_meter, 'reused': reused_meter}, 'cases': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    for name in ('workload', 'parity'):
        mode = modes.add_parser(name)
        for key in ('roster', 'fit', 'lock', 'original', 'output'):
            mode.add_argument('--'+key, type=Path, required=True)
    modes.choices['workload'].add_argument('--workload', type=Path, required=True)
    modes.choices['parity'].add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    modes.choices['parity'].add_argument('--threads', type=int, default=4)
    args = cli.parse_args()
    if args.stage == 'parity':
        torch.set_num_threads(args.threads)
        parity(args)
    else:
        workload(args)
