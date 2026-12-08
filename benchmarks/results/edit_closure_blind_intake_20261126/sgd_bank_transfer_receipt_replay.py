"""Screen past transfer recaps against the frozen SGD one-read decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_bank_transfer_receipt as policy
from experiments.io import atomic_json, sha
from . import sgd_bank_account_roles_replay as base


BASE, FLIGHT, JOINT = base.BASE, base.FLIGHT, base.JOINT


def replay(data, split, configuration, recap_mode, archive):
    runtime, selection, *_ = configuration
    pending = {k: r for k, r in archive.items() if k[1].startswith('Banks_')}
    route = runtime['booking_receipt_route']
    for key, fold, menu, dialogue, prefix, visible, decoder, before, protected in base.stream(data, split, runtime):
        old = pending.pop(key)
        incumbent, prior = old['picks']['chosen'], old['payoffs'][base.FROZEN]
        if (menu, fold) != (old['history'], old['fold']):
            raise ValueError(f'The original bank roster or address menu changed at {key}')
        certificate = policy.evidence(visible, prefix.turn, menu)
        if certificate != policy.evidence(dialogue, prefix.turn, menu):
            raise ValueError(f'A transfer receipt used hidden values at {key}')
        edits, receipts, kind = certificate
        row = {'key': key, 'history': menu, 'fold': fold, 'incumbent': incumbent, 'prior': prior,
               'claims': [[e.slot, e.value] for e in edits], 'source': kind,
               'pick': dict.fromkeys(base.MODES, incumbent), 'payoffs': dict.fromkeys(base.MODES, prior)}
        if edits:
            public = replace(prefix, fields=(), reference=())
            q, raw = BASE.REPLAY.parent.response_tables(visible, public, decoder, runtime, menu)
            dims = tuple(map(len, visible.domains))
            grid = BASE.state_grid(dims)
            codes = [np.ravel_multi_index(states.T, dims) for states in raw]
            facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap_mode)
            choice, closed = BASE.policy.compose(visible, prefix.turn, menu, grid, codes, before,
                                                 protected, q, selection, facts)
            proposals = base.parent.policy.proposals(visible, public, menu)
            if any(proposals.values()):
                original, _, _ = base.parent.policy.tables(grid, dims, menu, before, closed, protected, facts, proposals)
                closed = original[base.FROZEN]
            established = {**{e.slot: e.value for e in facts.edits}, **protected}
            supported = tuple(e for e in edits if established.get(e.slot, e.value) == e.value)
            agrees = tuple(e for e in supported if public.posterior[e.slot].argmax() == e.value)
            variants = {}
            for mode, claims in (('explicit_update', supported), ('reader_agrees', agrees)):
                panels = policy.roles.compile_tables(grid, dims, menu, before, closed, established, claims)
                variants[mode] = variants[mode+'_and_route'] = panels
                row['pick'][mode+'_and_route'] = policy.booking.decide(
                    panels, grid, menu, incumbent, route['margin'], {e.slot: e.value for e in claims}, receipts)
            target, actual = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
            gold = np.ravel_multi_index(target, dims)
            if choice != incumbent or base.parent.points(closed, actual, gold) != prior:
                raise ValueError(f'The original all-address banking baseline changed at {key}')
            row.update(payoffs={mode: base.parent.points(tables, actual, gold) for mode, tables in variants.items()},
                       source_stamp=edits[0].stamp,
                       receipt_checks=[[q, receipts[tuple(address)], actual[q]] for q, address in enumerate(menu)
                                       if tuple(address) in receipts],
                       terminal_mismatches=[e.slot for e in edits if target[e.slot] != e.value])
        yield row
    if pending:
        raise ValueError('The original bank roster did not reproduce')


def summary(rows):
    witnessed = [row for row in rows if row['claims']]
    return {'witnessed_frames_by_source': dict(Counter(row['source'] for row in witnessed)),
            'witnessed_dialogues': len({row['key'][0] for row in witnessed}),
            'wrong_terminal_frames': sum(bool(row['terminal_mismatches']) for row in witnessed),
            'receipt_checks': sum(len(row['receipt_checks']) for row in witnessed),
            'wrong_receipt_checks': sum(given != actual for row in witnessed for _, given, actual in row['receipt_checks']),
            'effects': {m: base.effects(rows, m) for m in base.MODES}}


def run(data, output):
    source = base.SOURCE/'development.json'
    parent = FLIGHT.READ(source)
    original = FLIGHT.READ(base.SOURCE/'freeze.json')
    if parent['freeze'] != sha(base.SOURCE/'freeze.json') or original['read_budget'] != 1 or original['selected'] != base.FROZEN:
        raise ValueError('The frozen one-read baseline changed')
    configuration = JOINT.route.load_configuration()
    recap_mode = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    train = list(replay(data, 'training', configuration, recap_mode, base.load_archive('training', parent)))
    stats = summary(train)
    effects = stats['effects']
    eps = base.parent.replay.EPS
    admitted = [m for m, s in effects.items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and all(v >= -eps for v in s['gain_pp'].values())
        and s['gain_pp']['iid25'] > eps]
    selected = max(admitted, key=lambda m: effects[m]['gain_pp']['iid25'], default=None)
    lock, trace = output/'freeze.json', output/'training.jsonl.gz'
    FLIGHT.DUMP(trace, train)
    atomic_json(lock, {'stage': 'bank_transfer_receipt_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                       'parent_report': sha(source), 'parent': parent['freeze'], 'trace': sha(trace), 'read_budget': 1,
                       'admitted': admitted, 'selected': selected, **stats})
    print('Training:', selected, {m: (e['claim_frames'], e['clean_repairs'], e['clean_regressions'],
                                     e['all_address_clean_regressions'], e['gain_pp']['iid25']) for m, e in effects.items()},
          {k: v for k, v in stats.items() if k != 'effects'}, flush=True)
    dev_archive = base.load_archive('development', parent)
    dev = list(replay(data, 'development', configuration, recap_mode, dev_archive))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, dev)
    family, paired = base.comparisons(dev, dev_archive, parent)
    stats = summary(dev)
    atomic_json(output/'development.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(lock), 'trace': sha(trace),
                'selected_by_training': selected, 'family': family, 'comparisons': paired, 'controls_source': parent['paired'], **stats})
    print('Development:', {m: (e['clean_repairs'], e['clean_regressions'], e['gain_pp']['iid25'])
                           for m, e in stats['effects'].items()}, {k: v for k, v in stats.items() if k != 'effects'}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
