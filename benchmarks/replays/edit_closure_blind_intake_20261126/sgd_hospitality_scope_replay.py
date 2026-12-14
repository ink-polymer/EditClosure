"""Replay quantity ownership in hotel rooms, lodging guests and restaurant reservations."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_bank_account_roles as closure
from benchmarks import edit_closure_sgd_channel_dominance as routing
from benchmarks import edit_closure_sgd_hospitality_scope as policy
from experiments.io import atomic_json, sha
from . import sgd_bank_account_roles_replay as base


BASE, FLIGHT, JOINT = base.BASE, base.FLIGHT, base.JOINT
FAMILIES = ('Hotels_', 'Restaurants_')


def frames(data, phase, runtime):
    if phase == 'training':
        _, decoder, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
        subset, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
        folds = {name: i for i, fold in enumerate(cuts['folds']) for name in fold['services']}
        for dialogue, prefix in BASE.REPLAY.parent.inputs.stream(data, subset):
            key = prefix.cluster, prefix.service, prefix.turn
            if not key[1].startswith(FAMILIES):
                continue
            menu = [[i, a[0]] for i, a in prefix.anchors]
            visible = BASE.STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
            before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR]) for i in range(len(menu))]
            protected = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier') |
                         BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
            yield key, folds[key[1]], menu, dialogue, prefix, visible, decoder, before, protected
        return
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    if assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
        raise ValueError('The archived development assets changed')
    models = BASE.NATIVE.load_models(data)
    pending = {k: {'history': r['addresses']} for k, r in roster.items()}
    for frame, _, _, prefix, _, _, dialogue, _ in BASE.NATIVE.SCREEN.model_records(
            dialogues, pending, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        if not key[1].startswith(FAMILIES):
            continue
        visible = BASE.NATIVE.witness.shared.previous.masked(dialogue, turn)
        public = replace(prefix, fields=(), reference=())
        plan, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
        menu = roster[key]['addresses']
        if plan['history'] != menu:
            raise ValueError(f'The frozen legal menu changed at {key}')
        all_addresses = dict(enumerate(range(len(menu))))
        anchors, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': all_addresses}, turn)
        before = [np.asarray(anchors[i][runtime['unread_mode']]) for i in all_addresses]
        yield key, None, menu, dialogue, prefix, visible, models.request, before, plan['carrier'] | plan['preference']
    if pending:
        raise ValueError('The archived development roster was not exhausted')


def replay(data, phase, configuration, recap_mode, archive):
    runtime, selection, *_ = configuration
    margin = runtime['booking_receipt_route']['margin']
    pending = {k for k in archive if k[1].startswith(FAMILIES)}
    for key, fold, menu, dialogue, prefix, visible, decoder, before, protected in frames(data, phase, runtime):
        old = archive[key]
        pending.remove(key)
        incumbent, prior = old['picks']['chosen'], old['payoffs'][base.FROZEN]
        if (menu, fold) != (old['history'], old['fold']):
            raise ValueError(f'The frozen quantity roster or legal menu changed at {key}')
        evidence = policy.evidence(visible, prefix.turn, menu, incumbent)
        if evidence != policy.evidence(dialogue, prefix.turn, menu, incumbent):
            raise ValueError(f'A quantity witness accessed hidden data at {key}')
        claims, receipts, extra = evidence
        row = {'key': key, 'history': menu, 'fold': fold, 'incumbent': incumbent, 'prior': prior,
               'claims': [[e.slot, e.value] for e in claims], 'sources': [e.source for e in claims],
               'pick': dict.fromkeys(base.MODES, incumbent), 'payoffs': dict.fromkeys(base.MODES, prior)}
        if claims:
            public = replace(prefix, fields=(), reference=())
            q, raw = BASE.REPLAY.parent.response_tables(visible, public, decoder, runtime, menu)
            dims = tuple(map(len, visible.domains))
            grid = BASE.state_grid(dims)
            codes = [np.ravel_multi_index(st.T, dims) for st in raw]
            facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap_mode)
            choice, closed = BASE.policy.compose(visible, prefix.turn, menu, grid, codes, before,
                                                 protected, q, selection, facts)
            proposals = base.parent.policy.proposals(visible, public, menu)
            if any(proposals.values()):
                variants, _, _ = base.parent.policy.tables(grid, dims, menu, before, closed, protected, facts, proposals)
                closed = variants[base.FROZEN]
            established = {**{e.slot: e.value for e in facts.edits}, **protected}
            allowed = tuple(e for e in claims if established.get(e.slot, e.value) == e.value)
            agrees = tuple(e for e in allowed if public.posterior[e.slot].argmax() == e.value)
            panels_by_mode = {}
            for mode, edits in (('explicit_update', allowed), ('reader_agrees', agrees)):
                panels = closure.compile_tables(grid, dims, menu, before, closed, established, edits)
                panels_by_mode[mode] = panels_by_mode[mode+'_and_route'] = panels
                terminal = {e.slot: e.value for e in edits}
                if terminal:
                    terminal.update({i: v for i, v in extra.items() if i not in terminal})
                row['pick'][mode+'_and_route'] = routing.choose(panels, grid, menu, incumbent, terminal, receipts, margin)
            target, actual = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
            answer = np.ravel_multi_index(target, dims)
            if choice != incumbent or base.parent.points(closed, actual, answer) != prior:
                raise ValueError(f'The frozen all-address result changed at {key}')
            row.update(payoffs={m: base.parent.points(p, actual, answer) for m, p in panels_by_mode.items()},
                       inaccurate=[e.source for e in claims if e.value != target[e.slot]],
                       inaccurate_route_claims=[i for i, v in extra.items() if v != target[i]],
                       receipt_checks=[[i, receipts[tuple(a)], actual[i]] for i, a in enumerate(menu) if tuple(a) in receipts])
        yield row
    if pending:
        raise ValueError('The archived hospitality roster did not reproduce')


def summaries(rows):
    groups = {'all': rows, 'hotels': [r for r in rows if r['key'][1].startswith('Hotels_')],
              'restaurants': [r for r in rows if r['key'][1].startswith('Restaurants_')]}
    return {name: {'effects': {m: base.effects(view, m) for m in base.MODES},
                   'claims': dict(Counter(s for r in view for s in r['sources'])),
                   'wrong_claims': dict(Counter(s for r in view for s in r.get('inaccurate', ()))),
                   'wrong_route_claims': sum(len(r.get('inaccurate_route_claims', ())) for r in view),
                   'wrong_receipts': sum(v != y for r in view for _, v, y in r.get('receipt_checks', ()))}
            for name, view in groups.items()}


def run(data, output):
    source = base.SOURCE/'development.json'
    parent = FLIGHT.READ(source)
    freeze = FLIGHT.READ(base.SOURCE/'freeze.json')
    if parent['freeze'] != sha(base.SOURCE/'freeze.json') or freeze['read_budget'] != 1 or freeze['selected'] != base.FROZEN:
        raise ValueError('The frozen one-read baseline changed')
    configuration = JOINT.route.load_configuration()
    recap_mode = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    archive = base.load_archive('training', parent)
    train = list(replay(data, 'training', configuration, recap_mode, archive))
    stats = summaries(train)
    # Untouched services contribute zero, including any service fold without a hospitality frame.
    eps = base.parent.replay.EPS
    folds = [{m: base.effects(view, m) for m in base.MODES} if (view := [r for r in train if r['fold'] == i]) else {}
             for i in range(4)]
    admitted = [m for m, s in stats['all']['effects'].items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and all(v >= -eps for v in s['gain_pp'].values())
        and s['gain_pp']['iid25'] > eps and all(not f or f[m]['gain_pp']['iid25'] >= -eps for f in folds)]
    selected = max(admitted, key=lambda m: stats['all']['effects'][m]['gain_pp']['iid25'], default=None)
    trace, lock = output/'training.jsonl.gz', output/'freeze.json'
    FLIGHT.DUMP(trace, train)
    atomic_json(lock, {'stage': 'hospitality_scope_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                      'parent': parent['freeze'], 'parent_report': sha(source), 'trace': sha(trace),
                      'read_budget': 1, 'original_frames': len(archive), 'groups': stats, 'folds': folds,
                      'admitted': admitted, 'selected': selected})
    print('Training', selected, stats, flush=True)
    archive = base.load_archive('development', parent)
    dev = list(replay(data, 'development', configuration, recap_mode, archive))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, dev)
    stats = summaries(dev)
    # Count both service subgroups in the same correction family as the pooled hospitality view.
    blocks = BASE.carrier.load(base.SOURCE/'paired.jsonl.gz')
    tests = len(base.MODES)*sum(1 + len(b['controls']) + len(b.get('official_controls', ())) for b in blocks)
    corrected = {**parent, 'family': parent['family']+2*tests}
    out = {}
    for group, view in (('all', dev), ('hotels', [r for r in dev if r['key'][1].startswith('Hotels_')]),
                        ('restaurants', [r for r in dev if r['key'][1].startswith('Restaurants_')])):
        family, out[group] = base.comparisons(view, archive, corrected)
    atomic_json(output/'development.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(lock),
               'trace': sha(trace), 'selected_by_training': selected, 'groups': stats, 'family': family,
               'controls_source': parent['paired'], 'comparisons': out})
    print('Development', stats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    run(**vars(cli.parse_args()))
