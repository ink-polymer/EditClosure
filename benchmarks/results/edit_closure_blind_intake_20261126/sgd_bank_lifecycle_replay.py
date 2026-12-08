"""Replay the combined receipt and first-balance lifecycle under one history read."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_bank_lifecycle as policy
from experiments.io import atomic_json, sha
from . import sgd_bank_account_roles_replay as base
from . import sgd_bank_balance_scope_replay as old_scope
from . import sgd_bank_transfer_receipt_replay as old_transfer


BASE, FLIGHT, JOINT = base.BASE, base.FLIGHT, base.JOINT


def checked_components(split):
    sources = {}
    for name, driver in (('balance-scope', old_scope), ('transfer-receipt', old_transfer)):
        root = FLIGHT.ROOT/f'sgd-bank-{name}-20261202'
        lock, report = FLIGHT.READ(root/'freeze.json'), FLIGHT.READ(root/'development.json')
        trace = root/f'{split}.jsonl.gz'
        expected = lock if split == 'training' else report
        if (lock['source'] != sha(driver.__file__) or lock['policy'] != sha(driver.policy.__file__)
                or report['freeze'] != sha(root/'freeze.json') or lock['read_budget'] != 1 or sha(trace) != expected['trace']):
            raise ValueError(f'The previous {name} {split} evidence changed')
        sources[name] = ({tuple(r['key']): r for r in BASE.carrier.load(trace)}, expected['trace'])
    return sources


def replay(data, split, configuration, recap_mode, archive, components):
    runtime, selection, *_ = configuration
    route = runtime['booking_receipt_route']
    pending = {k for k in archive if k[1].startswith('Banks_')}
    earlier_scope, earlier_recap = (components[name][0] for name in ('balance-scope', 'transfer-receipt'))
    if earlier_scope.keys() != pending or earlier_recap.keys() != pending:
        raise ValueError('The original banking component rosters changed')
    for key, fold, menu, dialogue, prefix, visible, decoder, before, protected in base.stream(data, split, runtime):
        pending.remove(key)
        original = archive[key]
        incumbent, prior = original['picks']['chosen'], original['payoffs'][base.FROZEN]
        if (menu, fold) != (original['history'], original['fold']):
            raise ValueError(f'The original bank roster changed at {key}')
        signal = policy.evidence(visible, prefix.turn, menu, route['selected'])
        if signal != policy.evidence(dialogue, prefix.turn, menu, route['selected']):
            raise ValueError(f'A lifecycle rule depended on a hidden value at {key}')
        edits, witnesses, source = signal
        legacy = policy.transfer.evidence(visible, prefix.turn, menu)
        recertified = source != 'new_balance' and signal != legacy
        row = {'key': key, 'history': menu, 'fold': fold, 'incumbent': incumbent, 'prior': prior,
               'claims': [[e.slot, e.value] for e in edits], 'source': source, 'recertified': recertified,
               'pick': dict.fromkeys(base.MODES, incumbent), 'payoffs': dict.fromkeys(base.MODES, prior)}
        if edits:
            public = replace(prefix, fields=(), reference=())
            q, raw = BASE.REPLAY.parent.response_tables(visible, public, decoder, runtime, menu)
            dims = tuple(map(len, visible.domains))
            grid = BASE.state_grid(dims)
            codes = [np.ravel_multi_index(table.T, dims) for table in raw]
            facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap_mode)
            choice, closed = BASE.policy.compose(visible, prefix.turn, menu, grid, codes, before,
                                                 protected, q, selection, facts)
            proposals = base.parent.policy.proposals(visible, public, menu)
            if any(proposals.values()):
                panels, _, _ = base.parent.policy.tables(grid, dims, menu, before, closed, protected, facts, proposals)
                closed = panels[base.FROZEN]
            established = {**{e.slot: e.value for e in facts.edits}, **protected}
            supported = tuple(e for e in edits if established.get(e.slot, e.value) == e.value)
            agrees = tuple(e for e in supported if public.posterior[e.slot].argmax() == e.value)
            alternatives = {}
            for mode, accepted in (('explicit_update', supported), ('reader_agrees', agrees)):
                panels = policy.transfer.roles.compile_tables(grid, dims, menu, before, closed, established, accepted)
                alternatives[mode] = alternatives[mode+'_and_route'] = panels
                row['pick'][mode+'_and_route'] = policy.transfer.booking.decide(
                    panels, grid, menu, incumbent, route['margin'], {e.slot: e.value for e in accepted}, witnesses)
            target, actual = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
            gold = np.ravel_multi_index(target, dims)
            if choice != incumbent or base.parent.points(closed, actual, gold) != prior:
                raise ValueError(f'The original all-address baseline changed at {key}')
            row.update(payoffs={m: base.parent.points(panels, actual, gold) for m, panels in alternatives.items()},
                       terminal_mismatches=[e.slot for e in edits if target[e.slot] != e.value],
                       receipt_checks=[[q, witnesses[tuple(a)], actual[q]] for q, a in enumerate(menu) if tuple(a) in witnesses])
        comparator = earlier_scope[key] if source == 'new_balance' else earlier_recap[key]
        if not recertified and (row['pick'], row['payoffs'], row['claims']) != (
                comparator['pick'], comparator['payoffs'], comparator['claims']):
            raise ValueError(f'A pre-existing component changed outside the normalization at {key}')
        yield row
    if pending:
        raise ValueError('The archived bank roster was not exhausted')


def summary(rows):
    return {'effects': {m: base.effects(rows, m) for m in base.MODES},
            'sources': dict(Counter(r['source'] for r in rows if r['claims'])),
            'recertified_frames': sum(r['recertified'] for r in rows),
            'wrong_terminal_frames': sum(bool(r.get('terminal_mismatches')) for r in rows),
            'receipt_checks': sum(len(r.get('receipt_checks', ())) for r in rows),
            'wrong_receipt_checks': sum(a != b for r in rows for _, a, b in r.get('receipt_checks', ())) }


def run(data, output):
    parent_path = base.SOURCE/'development.json'
    parent = FLIGHT.READ(parent_path)
    original = FLIGHT.READ(base.SOURCE/'freeze.json')
    if parent['freeze'] != sha(base.SOURCE/'freeze.json') or original['read_budget'] != 1 or original['selected'] != base.FROZEN:
        raise ValueError('The original frozen one-read baseline changed')
    configuration = JOINT.route.load_configuration()
    recap_mode = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    components = checked_components('training')
    train = list(replay(data, 'training', configuration, recap_mode, base.load_archive('training', parent), components))
    stats = summary(train)
    eps = base.parent.replay.EPS
    admitted = [m for m, s in stats['effects'].items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and all(v >= -eps for v in s['gain_pp'].values())
        and s['gain_pp']['iid25'] > eps]
    selected = max(admitted, key=lambda m: stats['effects'][m]['gain_pp']['iid25'], default=None)
    lock, trace = output/'freeze.json', output/'training.jsonl.gz'
    FLIGHT.DUMP(trace, train)
    atomic_json(lock, {'stage': 'bank_lifecycle_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                       'parent': parent['freeze'], 'parent_report': sha(parent_path), 'trace': sha(trace), 'read_budget': 1,
                       'component_traces': {name: digest for name, (_, digest) in components.items()},
                       'admitted': admitted, 'selected': selected, **stats})
    print('Training', selected, stats, flush=True)
    archive = base.load_archive('development', parent)
    components = checked_components('development')
    dev = list(replay(data, 'development', configuration, recap_mode, archive, components))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, dev)
    family, paired = base.comparisons(dev, archive, parent)
    stats = summary(dev)
    atomic_json(output/'development.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(lock), 'trace': sha(trace),
                'selected_by_training': selected, 'family': family, 'comparisons': paired, 'controls_source': parent['paired'],
                'component_traces': {name: digest for name, (_, digest) in components.items()}, **stats})
    print('Development', stats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    run(**vars(cli.parse_args()))
