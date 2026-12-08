"""Freeze a source-disjoint DAG screening extension with 32 ID templates."""

from argparse import ArgumentParser
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from experiments.data import Program, context_text, edit_text, generate_program, sample_case
from experiments.io import atomic_json, sha
from experiments.run import evaluation_case_seed
from . import edit_closure_dag_acceptance as original
from . import edit_closure_dag_screen as screen
from .edit_closure_formal_preflight import independent_dag_packets


ID_SOURCES = 32


def parent_paths(campaign):
    root = campaign/'dag-text-update'
    return SimpleNamespace(roster=campaign/'dag-holdout-roster.json', fit=root/'freeze.json',
                           lock=root/'a100'/'lock.json',
                           predictions=[root/'a100'/n for n in ('candidate.json', 'exact-reference.json')])


def original_ids(parent):
    keys = [entry['id'] for group in parent['entries'].values() for entry in group]
    if len(keys) != len(set(keys)):
        raise ValueError('The original DAG screening roster repeats a source')
    return set(keys)


def extended_id_entries(formal, parent, excluded):
    rng = random.Random(parent['generator_seed'])
    taken = set(excluded) | original_ids(parent)
    settings = formal['data']
    entries = list(parent['entries']['id'])
    for _ in range(10000):
        family = rng.choice(('chains', 'fanout'))
        program = generate_program(rng, rng.choice(settings['train_sizes']), settings['roots'], family)
        template = program.template_hash()
        if template in taken:
            continue
        taken.add(template)
        entries.append({'id': template, 'program': program.public(), 'internal_diamond': program.has_internal_diamond()})
        if len(entries) == ID_SOURCES:
            return entries
    raise ValueError('The ID generator has insufficient disjoint templates')


def make_roster(formal, parent, parent_path, exclusion_path, plan_path):
    evidence = screen.read(exclusion_path)
    plan = screen.read(plan_path)
    excluded = set(evidence['ids'])
    if (len(excluded) != len(evidence['ids']) or len(excluded) != parent['excluded_ids']
            or evidence['sources'] != parent['sources'] or parent['formal'] != sha(original.FORMAL)
            or parent['data_source'] != sha(original.ROOT/'experiments/data.py')
            or parent['source'] != sha(original.__file__) or evidence['parent_roster'] != sha(parent_path)
            or plan['roster'] != sha(parent_path)):
        raise ValueError('The expanded roster must start from the original verified source exclusion')
    if excluded & original_ids(parent):
        raise ValueError('An original holdout template overlaps the archived source population')
    entries = {**parent['entries'], 'id': extended_id_entries(formal, parent, excluded)}
    sampling = {**formal, 'data_seed': parent['generator_seed']}
    appended = []
    for entry in entries['id'][len(parent['entries']['id']):]:
        for schedule in parent['schedules']:
            seed = evaluation_case_seed(sampling, entry, schedule)
            case = sample_case(entry, random.Random(seed), max(parent['horizons']), parent['protocol'], schedule)
            appended.append({'group': 'id', 'program_id': entry['id'], 'schedule': schedule, 'seed': seed,
                             'initial_prompt': context_text(case['program'], case['initial']),
                             'edit_prompts': [edit_text(e['index'], e['new']) for e in case['edits']]})
    return {**parent, 'stage': 'dag_screening_roster_expanded', 'source': sha(__file__),
            'parent_roster': sha(parent_path), 'exclusion_sha256': sha(exclusion_path), 'planning_audit': sha(plan_path),
            'entries': entries, 'cases': [*parent['cases'], *appended]}


def make_lock(parent_lock, parent_lock_path, plan_path, roster_path):
    plan = screen.read(plan_path)
    selected = [row for row in plan['single_contrast_scenario']['sizes']
                if row['single_contrast_scenario_probability'] >= .90]
    if (plan['lock'] != sha(parent_lock_path) or plan['family'] != parent_lock['family']
            or not selected or min(row['sources'] for row in selected) != ID_SOURCES):
        raise ValueError('The expanded ID size must match the pre-inference audit scenario')
    return {**parent_lock, 'roster': sha(roster_path), 'expanded_source': sha(__file__),
            'parent_lock': sha(parent_lock_path), 'planning_audit': sha(plan_path)}


def verify(campaign, expanded, *, live_sources=False):
    args = parent_paths(campaign)
    lock, _, parent = screen.inputs(args)
    formal = screen.read(original.FORMAL)
    roster_path, excluded, expanded_lock = (expanded/name for name in ('roster.json', 'exclusion.json', 'lock.json'))
    plan = campaign/'dag-gate-resolution-20261130.json'
    replayed = make_roster(formal, parent, args.roster, excluded, plan)
    if replayed != screen.read(roster_path) or make_lock(lock, args.lock, plan, roster_path) != screen.read(expanded_lock):
        raise ValueError('The expanded DAG inputs do not match the frozen extension')
    entries = replayed['entries']
    keys = original_ids(replayed)
    if keys & set(screen.read(excluded)['ids']) or any(
            Program.from_dict(row['program']).template_hash() != row['id'] for group in entries.values() for row in group):
        raise ValueError('A DAG template overlaps an excluded source or has a mismatched ID')
    if live_sources:
        from_disk, digests = original.exclude(formal)
        if screen.read(excluded) != {'ids': sorted(from_disk), 'sources': digests, 'parent_roster': sha(args.roster)}:
            raise ValueError('The live excluded source population changed')
    packets = [expanded/n for n in ('candidate.json', 'exact-reference.json')]
    evidence = independent_dag_packets(SimpleNamespace(roster=roster_path, fit=args.fit, lock=expanded_lock, predictions=packets))
    for new, old in zip(packets, args.predictions, strict=True):
        prior = screen.read(old)['rows']
        if screen.read(new)['rows'][:len(prior)] != prior:
            raise ValueError('An inherited DAG prediction or input differs from its original packet')
    if evidence['candidate_exact_trajectories'] != evidence['cases']:
        raise ValueError('An expanded DAG candidate prediction differs from the exact reference')
    return {**evidence, 'stage': 'expanded_dag_references_verified', 'roster': sha(roster_path),
            'exclusion_sha256': sha(excluded), 'group_sources': {g: len(rows) for g, rows in entries.items()},
            'inherited_sources': len(original_ids(parent)), 'added_sources': len(keys)-len(original_ids(parent)),
            'family': lock['family']}


def prepare(campaign, output):
    torch.set_num_threads(2)
    args = parent_paths(campaign)
    lock, _, parent = screen.inputs(args)
    independent_dag_packets(args)
    formal = screen.read(original.FORMAL)
    excluded, digests = original.exclude(formal)
    output.mkdir(parents=True)
    exclusion = output/'exclusion.json'
    atomic_json(exclusion, {'ids': sorted(excluded), 'sources': digests, 'parent_roster': sha(args.roster)})
    roster_path, lock_path = output/'roster.json', output/'lock.json'
    plan = campaign/'dag-gate-resolution-20261130.json'
    atomic_json(roster_path, make_roster(formal, parent, args.roster, exclusion, plan))
    atomic_json(lock_path, make_lock(lock, args.lock, plan, roster_path))
    for arm, filename in zip(screen.REFERENCES, ('candidate.json', 'exact-reference.json'), strict=True):
        screen.predict(SimpleNamespace(roster=roster_path, fit=args.fit, lock=lock_path, arm=arm, output=output/filename))
    result = verify(campaign, output)
    atomic_json(output/'verification.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--live-sources', action='store_true')
    args = parser.parse_args()
    if args.verify:
        print(verify(args.campaign, args.output, live_sources=args.live_sources), flush=True)
    else:
        prepare(args.campaign, args.output)
