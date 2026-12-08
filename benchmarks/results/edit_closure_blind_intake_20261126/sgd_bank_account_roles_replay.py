"""Screen explicit account roles on archived training and development SGD only."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_bank_account_roles as roles
from experiments.io import atomic_json, sha
from . import sgd_confirmed_repairs_replay as parent
from .verify_sgd_room_ownership import expected


BASE, FLIGHT, JOINT = parent.BASE, parent.FLIGHT, parent.JOINT
SOURCE = FLIGHT.ROOT/'sgd-confirmed-repairs-20261202'
FROZEN = parent.policy.MERGED
CHANNELS = parent.replay.CHANNELS
MODES = ('explicit_update', 'reader_agrees', 'explicit_update_and_route', 'reader_agrees_and_route')


def stream(data, split, runtime):
    if split == 'training':
        _, decoder, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
        subset, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
        folds = {service: i for i, fold in enumerate(cuts['folds']) for service in fold['services']}
        for dialogue, prefix in BASE.REPLAY.parent.inputs.stream(data, subset):
            key = prefix.cluster, prefix.service, prefix.turn
            menu = [[i, a[0]] for i, a in prefix.anchors]
            if not prefix.service.startswith('Banks_'):
                continue
            visible = BASE.STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
            before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR])
                      for i in range(len(menu))]
            protected = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier') |
                         BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
            yield key, folds[key[1]], menu, dialogue, prefix, visible, decoder, before, protected
        return
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    if assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
        raise ValueError('The archived development assets changed')
    models = BASE.NATIVE.load_models(data)
    pending = {key: {'history': row['addresses']} for key, row in roster.items()}
    for frame, _, _, prefix, _, _, dialogue, _ in BASE.NATIVE.SCREEN.model_records(
            dialogues, pending, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        if not key[1].startswith('Banks_'):
            continue
        visible = BASE.NATIVE.witness.shared.previous.masked(dialogue, turn)
        public = replace(prefix, fields=(), reference=())
        menu = roster[key]['addresses']
        plan, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
        if plan['history'] != menu:
            raise ValueError(f'The original development legal menu changed at {key}')
        indices = dict(enumerate(range(len(menu))))
        anchors, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': indices}, turn)
        before = [np.asarray(anchors[i][runtime['unread_mode']]) for i in indices]
        yield key, None, menu, dialogue, prefix, visible, models.request, before, plan['carrier'] | plan['preference']
    if pending:
        raise ValueError('The archived development roster was only partially consumed')


def replay(data, split, configuration, recap_mode, original):
    runtime, selection, *_ = configuration
    archive = {key: row for key, row in original.items() if key[1].startswith('Banks_')}
    route = runtime['booking_receipt_route']
    for key, fold, menu, dialogue, prefix, visible, decoder, before, protected in stream(data, split, runtime):
        frozen = archive.pop(key)
        if frozen['history'] != menu or frozen['fold'] != fold:
            raise ValueError(f'Frozen banking frame metadata changed at {key}')
        incumbent = frozen['picks']['chosen']
        prior = frozen['payoffs'][FROZEN]
        edits = roles.claims(visible, prefix.turn)
        row = {'key': key, 'history': menu, 'fold': fold, 'incumbent': incumbent, 'prior': prior,
               'claims': [[e.slot, e.value] for e in edits], 'pick': dict.fromkeys(MODES, incumbent),
               'payoffs': dict.fromkeys(MODES, prior)}
        if edits:
            if edits != roles.claims(dialogue, prefix.turn):
                raise ValueError(f'An account claim used hidden data at {key}')
            public = replace(prefix, fields=(), reference=())
            base_pick, raw = BASE.REPLAY.parent.response_tables(visible, public, decoder, runtime, menu)
            dims = tuple(map(len, visible.domains))
            grid = BASE.state_grid(dims)
            original_codes = [np.ravel_multi_index(t.T, dims) for t in raw]
            facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap_mode)
            choice, closed = BASE.policy.compose(visible, prefix.turn, menu, grid, original_codes, before,
                                                 protected, base_pick, selection, facts)
            proposals = parent.policy.proposals(visible, public, menu)
            if any(proposals.values()):
                options, _, _ = parent.policy.tables(grid, dims, menu, before, closed, protected, facts, proposals)
                closed = options[FROZEN]
            established = {**{e.slot: e.value for e in facts.edits}, **protected}
            # Previously supported public repairs retain precedence on overlapping slots.
            prior_claims = tuple(e for group in proposals.values() for e in group)
            guarded = {e.slot: e.value for e in prior_claims} | established
            receipts = roles.booking.evidence(visible, prefix.turn, menu)[route['selected']][1]
            if receipts != roles.booking.evidence(dialogue, prefix.turn, menu)[route['selected']][1]:
                raise ValueError(f'An account receipt used hidden data at {key}')
            options = {}
            for mode, evidence in (('explicit_update', edits), ('reader_agrees', tuple(
                    e for e in edits if public.posterior[e.slot].argmax() == e.value))):
                allowed = tuple(e for e in evidence if guarded.get(e.slot, e.value) == e.value
                                and not any(p.slot == e.slot and p.value != e.value for p in prior_claims))
                panels = roles.compile_tables(grid, dims, menu, before, closed, guarded, allowed)
                row['pick'][mode+'_and_route'] = roles.booking.decide(
                    panels, grid, menu, incumbent, route['margin'], {e.slot: e.value for e in allowed}, receipts)
                options[mode] = options[mode+'_and_route'] = panels
            # Score only after determining all public claims, updates and read choices.
            target, actual = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
            answer = np.ravel_multi_index(target, dims)
            if choice != incumbent or parent.points(closed, actual, answer) != prior:
                raise ValueError(f'The frozen all-address bank baseline changed at {key}')
            row['payoffs'] = {name: parent.points(panels, actual, answer) for name, panels in options.items()}
        yield row
    if archive:
        raise ValueError('Archived banking frames are missing from the raw replay')


def effects(rows, mode):
    delta = {channel: [] for channel in CHANNELS}
    switches = regressions = 0
    for row in rows:
        old, new = row['prior'], row['payoffs'][mode]
        q0, q1 = row['incumbent'], row['pick'][mode]
        switches += q0 != q1
        regressions += sum(n[0] < o[0] for o, n in zip(old, new, strict=True))
        for channel in CHANNELS:
            delta[channel].append(float(expected(new[q1], channel)-expected(old[q0], channel)))
    return {'frames': len(rows), 'claim_frames': sum(bool(r['claims']) for r in rows), 'switches': switches,
            'clean_repairs': sum(v > 0 for v in delta['clean']), 'clean_regressions': sum(v < 0 for v in delta['clean']),
            'all_address_clean_regressions': regressions,
            'gain_pp': {channel: 100*float(np.mean(v)) for channel, v in delta.items()}}


def load_archive(split, report):
    trace = SOURCE/f'{split}.jsonl.gz'
    digest = FLIGHT.READ(SOURCE/'freeze.json')['training_trace'] if split == 'training' else report['trace']
    if sha(trace) != digest:
        raise ValueError(f'The frozen {split} ledger changed')
    return {tuple(r['key']): r for r in BASE.carrier.load(trace)}


def comparisons(rows, archive, report):
    trace = SOURCE/'paired.jsonl.gz'
    if sha(trace) != report['paired']:
        raise ValueError('The archived paired controls changed')
    blocks = list(BASE.carrier.load(trace))
    if tuple(block['channel'] for block in blocks) != CHANNELS:
        raise ValueError('The archived paired controls omit a noise law')
    family = report['family'] + len(MODES)*sum(1 + len(b['controls']) + len(b.get('official_controls', ())) for b in blocks)
    keys = [tuple(r['key']) for r in rows]
    results = dict((mode, {}) for mode in MODES)
    for block in blocks:
        channel = block['channel']
        regular = {tuple(r['key']): r['points'] for r in block['scores']}
        names = [FROZEN, *block['controls'], *block.get('official_controls', ())]
        official = {tuple(r['key']): r['points'][1:] for r in block.get('official_scores', ())}
        if len(names) != len(set(names)) or regular.keys() != archive.keys() or (official and official.keys() != regular.keys()):
            raise ValueError('A reported control changed its comparison coverage')
        for mode in MODES:
            points = []
            for key, row in zip(keys, rows, strict=True):
                prior, revised = row['prior'], row['payoffs'][mode]
                before = float(expected(prior[row['incumbent']], channel))
                if before != regular[key][0]:
                    raise ValueError(f'The archived bank score changed at {key}/{channel}')
                candidate = float(expected(revised[row['pick'][mode]], channel))
                picks = archive[key]['picks']
                controls = [float(expected(revised[picks[name]], channel)) if name in JOINT.SAME_DECODER else point
                            for name, point in zip(block['controls'], regular[key][1:], strict=True)]
                points.append([candidate, before, *controls, *official.get(key, ())])
            results[mode][channel] = BASE.carrier.native.contrast(keys, points, names, family)
    return family, results


def run(data, output):
    freeze, report, verified = (FLIGHT.READ(SOURCE/f'{name}.json') for name in ('freeze', 'development', 'verification'))
    if freeze['selected'] != FROZEN or freeze['read_budget'] != 1 or report['freeze'] != sha(SOURCE/'freeze.json'):
        raise ValueError('The archived banking parent did not reproduce')
    if verified['frozen_training_sha256'] != report['freeze']:
        raise ValueError('The archived parent verification no longer matches')
    configuration = JOINT.route.load_configuration()
    recap_mode = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    archive = load_archive('training', report)
    rows = list(replay(data, 'training', configuration, recap_mode, archive))
    scores = {m: effects(rows, m) for m in MODES}
    admitted = [m for m, s in scores.items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and all(
        v >= -parent.replay.EPS for v in s['gain_pp'].values()) and s['gain_pp']['iid25'] > parent.replay.EPS]
    selected = max(admitted, key=lambda m: scores[m]['gain_pp']['iid25'], default=None)
    train = output/'training.jsonl.gz'
    FLIGHT.DUMP(train, rows)
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'policy': sha(roles.__file__), 'parent': report['freeze'],
                       'training': sha(train), 'scores': scores, 'selected': selected, 'read_budget': 1})
    print('Training:', selected, scores, flush=True)
    archive = load_archive('development', report)
    rows = list(replay(data, 'development', configuration, recap_mode, archive))
    dev = output/'development.jsonl.gz'
    FLIGHT.DUMP(dev, rows)
    scores = {m: effects(rows, m) for m in MODES}
    family, paired = comparisons(rows, archive, report)
    atomic_json(output/'development.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(lock),
                'trace': sha(dev), 'scores': scores, 'selected_by_training': selected,
                'family': family, 'comparisons': paired, 'controls_source': report['paired'],
                'baseline_clean_correct': sum(r['prior'][r['incumbent']][0] for r in rows)})
    print('Development:', scores, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
