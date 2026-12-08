"""Verify every single-root transition and the locked repeated-write DAG traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from experiments.data import Program, apply_edit, context_text, digest, edit_text, evaluate
from experiments.io import atomic_json, sha
from . import dag
from . import edit_closure_dag_screen as screen


def check_trace(graph, initial, edits, table, locked_states=None):
    text = context_text(graph, initial)
    predictions, costs = screen.candidate.execute(text, [edit_text(*e) for e in edits], table)
    before = tuple(evaluate(graph, initial))
    if predictions[0] != before:
        raise ValueError('The learned table did not reproduce the initial state')
    if locked_states is not None and [''.join(map(str, state)) for state in predictions] != locked_states:
        raise ValueError('A repeated-write trace differs from the frozen prediction')
    roots = tuple(initial)
    children = [set() for _ in range(graph.n)]
    for node, (_, parents) in enumerate(graph.rules, graph.roots):
        for parent in parents:
            children[parent].add(node)
    reachable = [len(graph.reachable(root))-1 for root in range(graph.roots)]
    uses = Counter(state_vectors=1)
    seen = set()
    previous_root = None
    for (target, new), observed, used in zip(edits, predictions[1:], costs, strict=True):
        changed = roots[target] != new
        roots = apply_edit(roots, target, new)
        after = tuple(evaluate(graph, roots))
        changed_nodes = [node for node, (u, v) in enumerate(zip(before, after, strict=True)) if u != v]
        parents_changed = set().union(*(children[n] for n in changed_nodes))
        if observed != after or used != len(parents_changed):
            raise ValueError('The closed transition or the number of affected gates did not reproduce')
        uses.update(transitions=1, state_vectors=1, changed_roots=int(changed), noops=int(not changed),
                    repeated_root=int(target in seen), consecutive_same_root=int(target == previous_root),
                    gate_calls=used, gates_recomputed_without_changing=int(used - sum(n >= graph.roots for n in changed_nodes)),
                    reachability_recompute_calls=reachable[target] if changed else 0,
                    changed_full_recompute_calls=len(graph.rules) if changed else 0,
                    full_recompute_calls=len(graph.rules))
        before = after
        seen.add(target)
        previous_root = target
    return uses


def exhaustive(graph, table):
    totals = Counter()
    for roots in product((0, 1), repeat=graph.roots):
        # Restore the original root after every nontrivial write, so the
        # tested outgoing assignments all start from the same state.
        writes = []
        for root, original in enumerate(roots):
            for value in (0, 1):
                writes.append((root, value))
                if value != original:
                    writes.append((root, original))
        totals.update(check_trace(graph, roots, writes, table))
    totals['initial_assignments'] = 1 << graph.roots
    totals['distinct_single_root_writes'] = totals['initial_assignments'] * graph.roots * 2
    return totals


def run(args):
    lock, fit, roster = screen.inputs(args)
    frozen = screen.read(args.predictions)
    screen.verify_packet(frozen, lock, sha(args.lock))
    if frozen['arm'] != screen.CANDIDATE:
        raise ValueError('Use the frozen candidate packet to check the repeated-write traces')
    entries = {entry['id']: (group, Program.from_dict(entry['program']))
               for group, records in roster['entries'].items() for entry in records}
    if len(entries) != sum(map(len, roster['entries'].values())):
        raise ValueError('The frozen program roster contains a duplicate source')
    table = fit['fit']['table']
    all_totals, trace_totals = defaultdict(Counter), defaultdict(Counter)
    exhaust_records = []
    for key, (group, graph) in entries.items():
        if graph.template_hash() != key:
            raise ValueError('A source identifier does not match the locked DAG')
        result = exhaustive(graph, table)
        all_totals[group].update(result)
        exhaust_records.append({'source': key, 'group': group, **result})
    traces = []
    for case, row in zip(roster['cases'], frozen['rows'], strict=True):
        if row['key'] != screen.case_key(case) or row['input'] != digest(case):
            raise ValueError('A repeated-write trajectory has a different input')
        group, graph = entries[case['program_id']]
        parsed, initial = screen.candidate.parse_context(case['initial_prompt'])
        if group != case['group'] or (parsed.roots, parsed.rules) != (graph.roots, graph.rules):
            raise ValueError('The public text does not describe the locked graph')
        edits = [screen.candidate.parse_edit(text) for text in case['edit_prompts']]
        result = check_trace(graph, initial, edits, table, row['states'])
        trace_totals[group].update(result)
        traces.append({'key': row['key'], 'group': group, **result})
    identity = {name: sha(getattr(args, name)) for name in ('roster', 'fit', 'lock', 'predictions')}
    atomic_json(args.output, {'stage': 'dag_closed_transition_and_work_audit', 'source': sha(__file__),
                              'scheduler': sha(dag.__file__), 'executor': sha(screen.candidate.__file__), **identity,
                              'programs': len(entries), 'trajectories': len(traces), 'exhaustive': dict(all_totals),
                              'locked_traces': dict(trace_totals), 'program_records': exhaust_records, 'trace_records': traces})
    print('Distinct transitions', sum(r['distinct_single_root_writes'] for r in all_totals.values()),
          'locked traces', len(traces), 'locked edit counts', {k: d['transitions'] for k, d in trace_totals.items()})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('roster', 'fit', 'lock', 'predictions', 'output'):
        cli.add_argument('--' + name, required=True, type=Path)
    run(cli.parse_args())
