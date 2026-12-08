"""Reassemble the original direct queries from exact, shape-preserving batches."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from experiments.data import apply_edit, context_text, sample_case
from experiments.io import atomic_json, read_frozen_run, sha
from . import audit_edit_closure_dag_direct_a100 as parity
from . import audit_edit_closure_dag_direct_reuse as direct
from . import edit_closure_dag_screen as screen


def query_plan(case, model):
    program, roots = screen.candidate.parse_context(case['initial_prompt'])
    if context_text(program, roots) != case['initial_prompt']:
        raise ValueError('The direct replay changed the original program text')
    rng = Random(case['seed'])
    edits = case['edit_prompts']
    sample_case({'program': program.public(), 'id': case['program_id']}, rng, len(edits),
                'new_only', case['schedule'])
    q = SimpleNamespace(cfg=model)
    batches = [(tuple(roots), tuple(nodes)) for nodes in direct.query_batches(q, program.n, rng)]
    for text in edits:
        roots = apply_edit(roots, *screen.candidate.parse_edit(text))
        batches.extend((tuple(roots), tuple(nodes)) for nodes in direct.query_batches(q, program.n, rng))
    return program, batches


def plans(cases, model):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case['program_id']].append(case)
    for pid, group in grouped.items():
        program, batches = query_plan(group[0], model)
        schedules = [(screen.case_key(group[0])[1], batches)]
        for case in group[1:]:
            graph, other = query_plan(case, model)
            if graph != program:
                raise ValueError('A locked program ID refers to different graphs')
            schedules.append((screen.case_key(case)[1], other))
        yield pid, program, schedules


class DirectReplay:
    """Each returned trajectory covers every original query in its original order."""

    def __init__(self, core, cases):
        self.core = core
        self.programs = {pid: (graph, schedules) for pid, graph, schedules in plans(cases, core.cfg)}
        self.current = None
        self.results = {}
        self.logical_batches = 0
        self.physical_batches = 0
        self.check_batches = 0

    def __call__(self, case):
        pid, schedule = screen.case_key(case)
        if pid != self.current:
            graph, schedules = self.programs[pid]
            logical = [item for _, batches in schedules for item in batches]
            before = self.core.meter.counts['direct_read_calls']
            assembled = parity.regrouped(self.core, graph, logical)
            self.physical_batches += self.core.meter.counts['direct_read_calls']-before
            self.logical_batches += len(logical)

            widths, _ = direct.layout(self.core.backbone.tokenizer, graph, logical)
            samples = {}
            for index, (roots, nodes) in enumerate(logical):
                shape = len(nodes), max(widths(roots)[node] for node in nodes)
                samples.setdefault(shape, index)
            indices = list(samples.values())
            original = parity.standard(self.core, graph, [logical[i] for i in indices])
            self.check_batches += len(indices)
            if any(not torch.equal(a, assembled[i]) for i, a in zip(indices, original, strict=True)):
                raise ValueError(f'A100 direct regrouping changed an original batch for {pid}')

            self.results = {}
            offset = 0
            for name, batches in schedules:
                end = offset+len(batches)
                vectors, _ = parity.vector_evidence(batches, assembled[offset:end], graph.n)
                self.results[name] = [list(map(int, row)) for row in vectors]
                offset = end
            if offset != len(assembled):
                raise ValueError('Direct regrouping lost a locked batch')
            self.current = pid
        result = self.results[schedule]
        if len(result) != len(case['edit_prompts'])+1:
            raise ValueError('Direct regrouping lost a locked state')
        return result


def evidence(report, lock, runtime, recorded, cuda, original=None):
    archive = report['archive']
    if (report['stage'] != 'archived_dag_direct_a100_regrouping' or report['source'] != sha(parity.__file__)
            or report['planner'] != sha(direct.__file__) or report['device'] != runtime['device']
            or report['versions'] != recorded or report['cuda_version'] != cuda
            or archive['archive_encoder'] != lock['models']['encoder'] or report['passed'] is not True
            or set(report['groups']) != set(direct.formal.GROUPS)):
        raise ValueError('Direct regrouping requires the matched frozen A100 parity receipt')
    if original is not None:
        _, _, archived_groups, archived_binding = parity.archive_inputs(original)
        if archive != archived_binding:
            raise ValueError('Direct regrouping was tested against a different original archive')
    for cell, group in report['groups'].items():
        rounds = group['rounds']
        if [r['order'] for r in rounds] != [['standard', 'regrouped'], ['regrouped', 'standard']]:
            raise ValueError('Direct regrouping parity is missing a declared timing round')
        for row in rounds:
            trajectories = row['trajectories']
            if len(trajectories) != 5 or row['passed'] is not True or row['standard_meter_matches_archive'] is not True:
                raise ValueError('Incomplete direct regrouping trajectory evidence')
            if original is not None:
                entry, frozen = archived_groups[cell]
                if group['program_id'] != entry['id'] or frozen.keys() != trajectories.keys():
                    raise ValueError('Direct regrouping used a different archived graph or schedules')
            for schedule, result in trajectories.items():
                states = result['archive_vectors']
                hashes = result['standard_logit_sha256']
                if (len(states) != archive['steps']+1 or states != result['standard_vectors']
                        or states != result['regrouped_vectors'] or len(hashes) != len(states)
                        or hashes != result['regrouped_logit_sha256']):
                    raise ValueError('Direct regrouping changed an archived logit or prediction')
                if original is not None and (result['archive_sha256'] != frozen[schedule]['archive_sha256']
                                             or states != frozen[schedule]['archive_vectors']):
                    raise ValueError('Direct regrouping parity binds different archived predictions')
    return {'mode': 'shape_preserving_direct', 'replay': sha(__file__), 'parity': report}


def workload(args):
    _, _, roster = screen.inputs(args)
    _, config, _, _ = read_frozen_run(args.original)
    model = config['model']
    tokenizer = AutoTokenizer.from_pretrained(model['hf_model'], revision=model['hf_revision'],
                                               local_files_only=True, trust_remote_code=False)
    summaries = []
    for pid, graph, schedules in plans(roster['cases'], model):
        logical = [item for _, batches in schedules for item in batches]
        _, shapes = direct.layout(tokenizer, graph, logical)
        summaries.append({'program': pid, 'original_batches': len(logical), 'check_batches': len(shapes),
                          'packed_batches': sum(max(map(len, slots)) for slots in shapes.values())})
    totals = {k: sum(row[k] for row in summaries) for k in ('original_batches', 'packed_batches', 'check_batches')}
    atomic_json(args.output, {'stage': 'expanded_dag_direct_regrouping_workload', 'lock': sha(args.lock),
                             'source': sha(__file__), 'programs': summaries, 'totals': totals})
    print(totals, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('roster', 'fit', 'lock', 'original', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    workload(parser.parse_args())
