"""Screen one-read banking scope expiration on the archived SGD training cohort."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_bank_balance_scope as policy
from experiments.io import atomic_json, sha
from . import sgd_bank_account_roles_replay as base


BASE, FLIGHT, JOINT = base.BASE, base.FLIGHT, base.JOINT


def replay(data, split, configuration, recap_mode, archive):
    runtime, selection, *_ = configuration
    pending = {k: row for k, row in archive.items() if k[1].startswith('Banks_')}
    route = runtime['booking_receipt_route']
    for key, fold, menu, dialogue, prefix, visible, decoder, before, protected in base.stream(data, split, runtime):
        old = pending.pop(key)
        incumbent = old['picks']['chosen']
        prior = old['payoffs'][base.FROZEN]
        if (menu, fold) != (old['history'], old['fold']):
            raise ValueError(f'The original bank roster or address menu changed at {key}')
        claim = policy.claim(visible, prefix.turn)
        scope = policy.balance_scope(visible, prefix.turn)
        if scope != policy.balance_scope(dialogue, prefix.turn):
            raise ValueError(f'The scope evidence inspected a hidden value at {key}')
        row = {'key': key, 'history': menu, 'fold': fold, 'incumbent': incumbent, 'scope': scope,
               'prior': prior, 'claims': [], 'pick': dict.fromkeys(base.MODES, incumbent),
               'payoffs': dict.fromkeys(base.MODES, prior)}
        if claim is not None:
            public = replace(prefix, fields=(), reference=())
            q, raw = BASE.REPLAY.parent.response_tables(visible, public, decoder, runtime, menu)
            dims = tuple(map(len, visible.domains))
            grid = BASE.state_grid(dims)
            codes = [np.ravel_multi_index(x.T, dims) for x in raw]
            facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap_mode)
            choice, closed = BASE.policy.compose(visible, prefix.turn, menu, grid, codes, before,
                                                 protected, q, selection, facts)
            proposals = base.parent.policy.proposals(visible, public, menu)
            if any(proposals.values()):
                panels, _, _ = base.parent.policy.tables(grid, dims, menu, before, closed, protected, facts, proposals)
                closed = panels[base.FROZEN]
            established = {**{e.slot: e.value for e in facts.edits}, **protected}
            receipts = policy.roles.booking.evidence(visible, prefix.turn, menu)[route['selected']][1]
            if receipts != policy.roles.booking.evidence(dialogue, prefix.turn, menu)[route['selected']][1]:
                raise ValueError(f'A receipt used hidden values at {key}')
            variants = {}
            for mode, enabled in (('explicit_update', True), ('reader_agrees', public.posterior[claim.slot].argmax() == 0)):
                if not enabled or established.get(claim.slot, 0) != 0:
                    variants[mode] = variants[mode+'_and_route'] = closed
                    continue
                panels = policy.roles.compile_tables(grid, dims, menu, before, closed, established, (claim,))
                variants[mode] = variants[mode+'_and_route'] = panels
                row['pick'][mode+'_and_route'] = policy.roles.booking.decide(
                    panels, grid, menu, incumbent, route['margin'], {claim.slot: 0}, receipts)
            # References and factual returns enter only after the plans and their one address are fixed.
            target, actual = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
            gold = np.ravel_multi_index(target, dims)
            if choice != incumbent or base.parent.points(closed, actual, gold) != prior:
                raise ValueError(f'The original all-address banking baseline changed at {key}')
            row.update(claims=[[claim.slot, claim.value]], target_empty=bool(target[claim.slot] == 0),
                       payoffs={name: base.parent.points(tables, actual, gold) for name, tables in variants.items()})
        yield row
    if pending:
        raise ValueError('The archived bank roster did not reproduce')


def run(data, output):
    source = base.SOURCE/'development.json'
    parent = FLIGHT.READ(source)
    freeze = FLIGHT.READ(base.SOURCE/'freeze.json')
    if parent['freeze'] != sha(base.SOURCE/'freeze.json') or freeze['read_budget'] != 1 or freeze['selected'] != base.FROZEN:
        raise ValueError('The frozen training scope or one-read baseline changed')
    configuration = JOINT.route.load_configuration()
    recap_mode = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    rows = list(replay(data, 'training', configuration, recap_mode, base.load_archive('training', parent)))
    scores = {m: base.effects(rows, m) for m in base.MODES}
    admitted = [m for m, s in scores.items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and all(
        v >= -base.parent.replay.EPS for v in s['gain_pp'].values()) and s['gain_pp']['iid25'] > base.parent.replay.EPS]
    selected = max(admitted, key=lambda m: scores[m]['gain_pp']['iid25'], default=None)
    trace, lock = output/'training.jsonl.gz', output/'freeze.json'
    FLIGHT.DUMP(trace, rows)
    atomic_json(lock, {'stage': 'bank_scope_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                       'parent': parent['freeze'], 'parent_report': sha(source), 'trace': sha(trace), 'read_budget': 1,
                       'scores': scores, 'admitted': admitted, 'selected': selected,
                       'scope_support': sum(row['scope'] is not None for row in rows),
                       'claim_conflicts': sum(not r['target_empty'] for r in rows if r['claims'])})
    print('Training scope', selected, {m: (s['claim_frames'], s['clean_repairs'], s['clean_regressions'],
                                          s['all_address_clean_regressions'], s['gain_pp']['iid25'])
                                       for m, s in scores.items()}, flush=True)
    dev_archive = base.load_archive('development', parent)
    rows = list(replay(data, 'development', configuration, recap_mode, dev_archive))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, rows)
    scores = {m: base.effects(rows, m) for m in base.MODES}
    family, paired = base.comparisons(rows, dev_archive, parent)
    atomic_json(output/'development.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(lock),
                'trace': sha(trace), 'scores': scores, 'selected_by_training': selected, 'family': family,
                'comparisons': paired, 'controls_source': parent['paired'],
                'scope_support': sum(row['scope'] is not None for row in rows),
                'claim_conflicts': sum(not r['target_empty'] for r in rows if r['claims'])})
    print('Development scope', {m: (s['claim_frames'], s['clean_repairs'], s['clean_regressions'], s['gain_pp']['iid25'])
                                 for m, s in scores.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
