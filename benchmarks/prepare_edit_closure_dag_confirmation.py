"""Freeze a single fresh confirmation of the complete independent DAG matrix."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from math import comb
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from experiments.data import context_text, edit_text, generate_program, sample_case
from experiments.io import atomic_json, sha
from experiments.run import evaluation_case_seed
from . import edit_closure_dag_acceptance as original
from . import edit_closure_dag_screen as screen
from . import prepare_edit_closure_dag_expanded as expansion
from .edit_closure_formal_preflight import independent_dag_packets


PILOT_REPORT = '7ca8d30b290f9c4b44b3bce1df3bab0997bc0dbd0c34f8b0ac7a189705d5672c'
SOURCES_PER_GROUP = 32
REFERENCE_NAMES = ('candidate.json', 'exact-reference.json')


def preregistration(campaign, pilot_report):
    pilot = campaign/'dag-text-update'/'expanded-id32'
    evidence = expansion.verify(campaign, pilot, live_sources=True)
    report = screen.read(pilot_report)
    parent_lock = screen.read(pilot/'lock.json')
    parent_roster = screen.read(pilot/'roster.json')
    original_ids = set(screen.read(pilot/'exclusion.json')['ids'])
    pilot_ids = expansion.original_ids(parent_roster)
    if (sha(pilot_report) != PILOT_REPORT or report['passed'] or report['lock'] != evidence['lock']
            or {case['program_id'] for case in report['cases']} != pilot_ids
            or original_ids & pilot_ids or report['family'] != parent_lock['family']):
        raise ValueError('Confirmation requires the original completed and unresolved pilot')
    seed_material = f"editclosure-dag-confirmation-1:{evidence['roster']}".encode()
    seed = int.from_bytes(sha256(seed_material).digest()[:8], 'big')
    family = parent_lock['family']
    tail = Fraction(1, 40*family)
    n = SOURCES_PER_GROUP
    needed = next(k for k in range(n+1) if Fraction(n-k, n)**n < tail)
    scenario = sum(comb(n, k)*Fraction(3, 8)**k*Fraction(5, 8)**(n-k) for k in range(needed, n+1))
    plan = {'stage': 'dag_independent_confirmation_preregistration', 'source': sha(__file__),
            'pilot_lock': evidence['lock'], 'pilot_roster': evidence['roster'], 'pilot_report': PILOT_REPORT,
            'original_exclusion': evidence['exclusion_sha256'], 'excluded_original': len(original_ids),
            'excluded_pilot': len(pilot_ids), 'groups': dict.fromkeys(original.CELLS, n),
            'generator_seed': seed, 'family': family, 'lower_tail': str(tail),
            'minimum_positive_sources_without_regressions': needed,
            'single_comparison_scenario_probability_at_3_of_8': float(scenario),
            'schedules': parent_roster['schedules'], 'horizons': parent_roster['horizons'],
            'arms': parent_lock['arms'], 'min_lower_bound_exclusive_pp': 0, 'confirmation_looks': 1}
    return plan, parent_roster, parent_lock, original_ids | pilot_ids


def roster_from_plan(plan, parent, excluded):
    formal = screen.read(original.FORMAL)
    settings = formal['data']
    rng = random.Random(plan['generator_seed'])
    used = set(excluded)
    entries, cases = {}, []
    sampling = {**formal, 'data_seed': plan['generator_seed']}
    for group, count in plan['groups'].items():
        rows = []
        sizes = settings['test_sizes' if group in ('size', 'joint') else 'train_sizes']
        for _ in range(10000):
            family = 'diamonds' if group in ('structure', 'joint') else rng.choice(('chains', 'fanout'))
            program = generate_program(rng, rng.choice(sizes), settings['roots'], family)
            template = program.template_hash()
            if template in used:
                continue
            used.add(template)
            rows.append({'id': template, 'program': program.public(),
                         'internal_diamond': program.has_internal_diamond()})
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f'Insufficient original-generator templates for {group}')
        entries[group] = rows
        for row in rows:
            for schedule in plan['schedules']:
                seed = evaluation_case_seed(sampling, row, schedule)
                case = sample_case(row, random.Random(seed), max(plan['horizons']), parent['protocol'], schedule)
                cases.append({'group': group, 'program_id': row['id'], 'schedule': schedule, 'seed': seed,
                              'initial_prompt': context_text(case['program'], case['initial']),
                              'edit_prompts': [edit_text(e['index'], e['new']) for e in case['edits']]})
    return {**parent, 'stage': 'dag_confirmation_roster', 'source': sha(__file__),
            'generator_seed': plan['generator_seed'], 'excluded_ids': len(excluded),
            'parent_roster': plan['pilot_roster'], 'entries': entries, 'cases': cases}


def lock_for(root, lock, plan):
    return {**lock, 'roster': sha(root/'roster.json'), 'confirmation_source': sha(__file__),
            'preregistration': sha(root/'preregistration.json'), 'parent_lock': plan['pilot_lock']}


def common_args(campaign, root):
    return SimpleNamespace(roster=root/'roster.json', lock=root/'lock.json',
                           fit=expansion.parent_paths(campaign).fit,
                           predictions=[root/name for name in REFERENCE_NAMES])


def verify(campaign, pilot_report, root):
    plan, parent, lock, excluded = preregistration(campaign, pilot_report)
    if (screen.read(root/'preregistration.json') != plan
            or screen.read(root/'roster.json') != roster_from_plan(plan, parent, excluded)
            or screen.read(root/'lock.json') != lock_for(root, lock, plan)):
        raise ValueError('The confirmation roster or preregistration changed')
    roster = screen.read(root/'roster.json')
    ids = expansion.original_ids(roster)
    if len(ids) != sum(plan['groups'].values()) or ids & excluded:
        raise ValueError('Confirmation overlaps a known training or evaluated DAG template')
    receipt = independent_dag_packets(common_args(campaign, root))
    if receipt['candidate_exact_trajectories'] != receipt['cases']:
        raise ValueError('The frozen confirmation candidate differs from the exact reference')
    return {'stage': 'dag_independent_confirmation_references_verified',
            'roster': sha(root/'roster.json'), 'preregistration': sha(root/'preregistration.json'),
            'pilot_report': plan['pilot_report'], 'group_sources': plan['groups'], 'excluded_ids': len(excluded),
            'family': plan['family'], **receipt}


def prepare(campaign, pilot_report, root):
    plan, parent, lock, excluded = preregistration(campaign, pilot_report)
    root.mkdir()
    atomic_json(root/'preregistration.json', plan)
    atomic_json(root/'roster.json', roster_from_plan(plan, parent, excluded))
    atomic_json(root/'lock.json', lock_for(root, lock, plan))
    args = common_args(campaign, root)
    for arm, path in zip(screen.REFERENCES, args.predictions, strict=True):
        screen.predict(SimpleNamespace(**vars(args), arm=arm, output=path))
    receipt = verify(campaign, pilot_report, root)
    atomic_json(root/'verification.json', receipt)
    print(receipt, flush=True)


def score(campaign, pilot_report, root, runs):
    if verify(campaign, pilot_report, root) != screen.read(root/'verification.json'):
        raise ValueError('The frozen confirmation reference proof changed')
    args = common_args(campaign, root)
    lock = screen.read(args.lock)
    args.predictions.extend(runs/f'{arm}.json' for arm in lock['arms'] if arm not in screen.REFERENCES)
    receipt = independent_dag_packets(args)
    if receipt['missing_arms']:
        raise ValueError('Confirmation requires all eight original neural controls')
    args.output = runs/'report.json'
    screen.score(args)
    result = screen.read(args.output)
    atomic_json(runs/'verification.json', {'preregistration': sha(root/'preregistration.json'),
                                           'report': sha(args.output), 'passed': result['passed'], **receipt})
    print('DAG confirmation:', sum(row['pp'][1] > 0 for row in result['comparisons']),
          '/', lock['family'], 'strictly positive lower bounds', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify', 'score'))
    for name in ('campaign', 'pilot-report', 'root'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--runs', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == 'prepare':
        prepare(args.campaign, args.pilot_report, args.root)
    elif args.action == 'verify':
        print(verify(args.campaign, args.pilot_report, args.root), flush=True)
    elif args.runs is None:
        parser.error('score requires --runs')
    else:
        score(args.campaign, args.pilot_report, args.root, args.runs)


if __name__ == '__main__':
    main()
