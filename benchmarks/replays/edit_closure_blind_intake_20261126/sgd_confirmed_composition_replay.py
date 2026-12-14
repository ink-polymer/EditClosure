"""Test confirmed room writes and category-guided reads on the shared SGD closure."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_hotel_room_scope as room
from benchmarks import edit_closure_sgd_public_receipt_route as routing
from benchmarks import edit_closure_sgd_scoped_revisions as scope
from experiments.io import atomic_json, sha
from . import sgd_pet_search_replay as pet


ROOT, STUDY, REPLAY, BASE, PEERS, CHANNELS = pet.ROOT, pet.STUDY, pet.REPLAY, pet.BASE, pet.PEERS, pet.CHANNELS
PARENT = ROOT/'sgd-pet-search-20261201'
CONTROL = 'prior_composite'
FILL, ROOM, ROUTE, BOTH = 'room_fill', 'confirmed_room', 'category_route', 'rooms_and_category_route'
ARMS = (FILL, ROOM, ROUTE, BOTH)
EPS = 1e-12


def evidence(visible, turn, history):
    rooms = room.proposals(visible, turn, history)
    _, categories = scope.category_requests(visible, turn)
    contrasts = tuple(edit for edit in categories if edit.source == 'contrastive_category_revision')
    return rooms['singular_fill'], rooms['singular_overwrite'], contrasts


def revised_panels(frame, visible, history, fixed, runtime, anchors, composed, rules, incumbent):
    public = replace(frame, fields=(), reference=())
    binding = pet.binding
    grid, dims, frozen, core, initial, protected = binding.rebuild(
        visible, public, history, fixed, runtime, anchors, composed)
    extra = binding.previous.policy.compose
    count_rules = tuple(edit for edits in binding.policy.proposals(visible, frame.turn, history).values()
                        for edit in edits)
    _, pet_rules = pet.policy.proposals(visible, frame.turn, history)
    count_tables = [extra(a, b, c, grid, paid, protected, count_rules)
                    for a, b, c, (paid, _) in zip(frozen, core, initial, history, strict=True)]
    active = [extra(a, b, c, grid, paid, protected, pet_rules)
              for a, b, c, (paid, _) in zip(frozen, core, count_tables, history, strict=True)]

    fill, overwrite, category = rules
    panels = {BASE: core, CONTROL: active, ROUTE: active}
    for arm, edits in ((FILL, fill), (ROOM, overwrite)):
        updated = [extra(a, b, c, grid, paid, protected, edits)
                   for a, b, c, (paid, _) in zip(frozen, core, active, history, strict=True)]
        slots = {edit.slot for edit in edits}
        for a, previous, after, (paid, _) in zip(frozen, active, updated, history, strict=True):
            delta = grid[previous] != grid[after]
            if (not set(np.flatnonzero(delta.any(axis=0))) <= slots or delta[:, paid].any()
                    or (delta.sum(axis=1) > 1).any() or ((grid[a] != grid[after]).sum(axis=1) > 2).any()
                    or any(np.any(delta[:, i] & (grid[after][:, i] != v)) for i, v in protected.items())):
                raise ValueError('A room write violated the original one-read closure')
        panels[arm] = updated
    panels[BOTH] = panels[ROOM]
    choices = dict.fromkeys(panels, incumbent)
    if category:
        edit, = category
        if protected.get(edit.slot, edit.value) == edit.value:
            terminal = {edit.slot: edit.value}
            receipts = scope.receipts(visible, frame.turn, history, allow_tentative=False)
            margin = runtime['booking_receipt_route']['margin']
            for arm in (ROUTE, BOTH):
                choices[arm] = routing.choose(panels[arm], grid, history, incumbent, terminal, receipts,
                                              margin)['uniform_and_rotation']
    return dims, panels, choices


def sweep(data, phase, fixed, runtime):
    source, digest = pet.load(PARENT, phase)
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input(phase)
    records = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = source.pop(key)
        history, incumbent = old['history'], old['choices'][pet.SCOPED]
        if history != [[i, meta[0]] for i, meta in prefix.anchors]:
            raise ValueError('The original legal read addresses changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        rules = evidence(visible, prefix.turn, history)
        if evidence(dialogue, prefix.turn, history) != rules:
            raise ValueError('A proposed edit depended on masked inputs')
        if rules[2] and scope.receipts(visible, prefix.turn, history, allow_tentative=False) != scope.receipts(
                dialogue, prefix.turn, history, allow_tentative=False):
            raise ValueError('A category read depended on a masked receipt')
        archived = old['scores'][pet.SCOPED]
        points = {BASE: old['scores'][BASE], **dict.fromkeys((CONTROL, *ARMS), archived)}
        choices = dict.fromkeys(points, incumbent)
        if any(rules):
            dims, tables, choices = revised_panels(prefix, visible, history, fixed, runtime,
                                                  anchors[key], composed[key], rules, incumbent)
            # The branch tables and read addresses are frozen when the scorer gets the references.
            target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
            gold = np.ravel_multi_index(target, dims)
            scored = {m: [STUDY.ORIG.score(table, gold, v-2) for table, v in zip(panel, actual, strict=True)]
                      for m, panel in tables.items()}
            if any(scored[m] != points[m] for m in (BASE, CONTROL)):
                raise ValueError('Rebuilt response tables disagreed with the two archived controls')
            points = scored
        records.append({'key': old['key'], 'history': history, 'peers': old['peers'], 'choices': choices,
                        'scores': points, 'endpoints': 0, 'cues': dict(zip((FILL, ROOM, ROUTE), map(bool, rules), strict=True))})
    if source:
        raise ValueError('The frozen frame roster changed')
    return records, digest


def summarize(rows):
    score = REPLAY.parent.scores
    summary = {}
    for mode in ARMS:
        deltas = {n: score(rows, mode, n)-score(rows, CONTROL, n) for n in CHANNELS}
        edits = [(r, int(delta)) for r, delta in zip(rows, deltas['clean'], strict=True) if delta]
        summary[mode] = {'changes': [{'key': row['key'], 'clean_delta': delta} for row, delta in edits],
                         'claims': sum(r['cues'].get(mode, any(r['cues'].values())) for r in rows),
                         'selected_reads_changed': sum(r['choices'][mode] != r['choices'][CONTROL] for r in rows),
                         'clean_repairs': sum(delta > 0 for _, delta in edits),
                         'clean_regressions': sum(delta < 0 for _, delta in edits),
                         'all_address_clean_regressions': sum(sum(a[0] < b[0] for a, b in
                            zip(r['scores'][mode], r['scores'][CONTROL], strict=True)) for r in rows),
                         'delta_pp': {n: 100.*float(d.mean()) for n, d in deltas.items()},
                         'missing_selected': sum(not r['scores'][mode][r['choices'][mode]][0] for r in rows),
                         'missing_all_responses': sum(not any(s[1] for s in r['scores'][mode]) for r in rows)}
    return summary


def contrasts(rows, mode, family):
    score = REPLAY.parent.scores
    controls = (CONTROL, *PEERS)
    output = {}
    for noise in CHANNELS:
        columns = [score(rows, m, noise) for m in (mode, CONTROL)]
        columns.extend(score(rows, mode, noise, peer) for peer in PEERS)
        output[noise] = pet.JOINT.budget.gate.comparisons(rows, np.column_stack(columns)[:, :, None],
                                                       {'metrics': ['state'], 'controls': controls}, family)['state']
    return output


def run(data, output):
    gate = pet.JOINT.budget.gate
    protocol = gate.pinned_protocol(sgd_candidate='offer_binding')['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, dev_digest = STUDY.AUDIT.load_run(data)
    output.mkdir()
    train, receipt = sweep(data, 'training', fixed, runtime)
    training, folds = summarize(train), []
    for fold in cuts['folds']:
        subset = [r for r in train if r['key'][1] in fold['services']]
        if len(subset) != fold['original_frames']:
            raise ValueError('One of the original training folds changed')
        folds.append(summarize(subset))
    admitted = [m for m, v in training.items() if v['clean_repairs'] and not v['clean_regressions']
                and not v['all_address_clean_regressions'] and v['delta_pp']['iid25'] > EPS
                and all(f[m]['delta_pp']['iid25'] >= -EPS for f in folds)]
    selected = max(admitted, key=lambda m: training[m]['delta_pp']['iid25'], default=None)
    trace, lock = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(trace, train)
    atomic_json(lock, {'source': sha(__file__), 'reader_assets': assets, 'read_budget': 1,
                       'rule_sources': {m.__name__: sha(m.__file__) for m in (room, routing, scope, pet)},
                       'prior_training': receipt, 'trace': sha(trace), 'selected': selected,
                       'admitted': admitted, 'training': training, 'folds': folds})
    print('Training admission', admitted, flush=True)

    dev, receipt = sweep(data, 'development', fixed, runtime)
    groups = {'all': dev, 'unseen_services': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    family_parent = PARENT/'development.json'
    family = STUDY.AUDIT.read(family_parent)['family']+len(groups)*len(CHANNELS)*len(ARMS)*(1+len(PEERS))
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    atomic_json(output/'development.json', {'stage': 'previously_used_development', 'read_budget': 1,
                'source': sha(__file__), 'prior_development': receipt, 'freeze': sha(lock), 'trace': sha(trace),
                'original_development': dev_digest, 'family': family, 'family_parent': sha(family_parent),
                'summaries': {name: summarize(rows) for name, rows in groups.items()},
                'comparisons': {name: {m: contrasts(rows, m, family) for m in ARMS} for name, rows in groups.items()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
