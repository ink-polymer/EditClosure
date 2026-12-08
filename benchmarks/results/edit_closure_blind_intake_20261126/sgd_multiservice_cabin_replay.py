"""Transport the training-selected cabin rule to the native multi-service development replay."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_cabin_alternatives as cabin
from benchmarks.edit_closure_sgd_booking_quantities import apply
from experiments.io import atomic_json, sha
from . import sgd_cabin_alternatives_replay as parent


NATIVE, UPDATES, NOISE = gate.sgd_replay, gate.SGD_UPDATES, gate.sgd_noise
CANDIDATE, REFERENCE, VARIANT = gate.CANDIDATE, 'frozen_native_offer_binding', 'alternative_replace'
SGD_MODE = UPDATES.OFFER_BINDING_MODE
PARENT = parent.ROOT/'sgd-cabin-alternatives-20261201'


def menu(data):
    """Build the complete old multi-service dev menu from the original request logs."""
    split = data/'dev'
    _, frames, raw = gate.intake.sgd(split, gate.intake.original_sgd_services(data))
    roster = {(key, row['service'], row['turn']): row for key, records in frames.items() for row in records}
    names = {key[:2] for key in roster}
    available, _, digest = NATIVE.SCREEN.read_split(split, multi=True)
    dialogues = [d for d in available if (d.cluster, d.service) in names]
    return roster, dialogues, {'split_view': digest, 'source_files': {Path(k).name: v for k, v in raw.items()}}


def edit_frame(d, prefix, history, rules, runtime, models, frozen):
    """Rebuild the native anchor and revise only the unpacked eligible branches."""
    visible = NATIVE.witness.shared.previous.masked(d, prefix.turn)
    if cabin.proposals(visible, prefix.turn, history)[VARIANT] != rules:
        raise ValueError('A cabin proposal used a hidden reading, target or future turn')
    plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
    if plan['history'] != history:
        raise ValueError('The rebuilt native legal menu changed')
    methods = CANDIDATE, *UPDATES.PEERS
    addresses = {m: history.index(frozen[m]['reads'][0]) for m in methods}
    tables, _ = UPDATES.unread.compile_tables(visible, {**plan, 'anchors': addresses}, prefix.turn)
    protected = plan['carrier'] | plan['preference']
    dims = tuple(map(len, d.domains))
    output = {}
    slot = rules[0].slot
    for m, q in addresses.items():
        paid, stamp = history[q]
        size = dims[paid]-2
        original = np.full(size, -1, dtype=np.intp)
        for branch in frozen[m]['branches']:
            state = np.ravel_multi_index(branch['state'], dims)
            for response in branch['responses']:
                if original[response-2] >= 0:
                    raise ValueError('A native response was emitted twice')
                original[response-2] = state
        if (original < 0).any():
            raise ValueError('A native response was omitted')
        anchor = np.asarray(tables[q][runtime['unread_mode']])
        revised = apply(anchor, original, grid, paid, protected, rules)
        changed = grid[revised] != grid[original]
        if (changed[:, paid].any() or (changed.sum(axis=1) != changed[:, slot]).any()
                or ((grid[revised] != grid[anchor]).sum(axis=1)>2).any()
                or any(np.any(changed[:, i] & (grid[revised][:, i] != v)) for i, v in protected.items())):
            raise ValueError('A cabin revision violated the native one-read closure')
        output[m] = NATIVE.pack((paid, stamp), grid[revised])
    return output


def replay(roster, dialogues, models, runtime):
    addresses = {k: r['addresses'] for k, r in roster.items()}
    original = {tuple(row['key']): row['arms'] for row in NATIVE.replay(dialogues, addresses, models, runtime)}
    if original.keys() != roster.keys():
        raise ValueError('The native candidate did not return the entire old development roster')

    claimed, touched_dialogues = {}, []
    for d in dialogues:
        selected = {t: addresses[d.cluster, d.service, t]
                    for t in range(len(d.turns)) if (d.cluster, d.service, t) in roster}
        visible = NATIVE.witness.shared.previous.masked(d, len(d.turns)-1)
        cues = {(d.cluster, d.service, t): claims for t, history in selected.items()
                if (claims := cabin.proposals(visible, t, history)[VARIANT])}
        if cues:
            claimed.update(cues)
            touched_dialogues.append(d)
    wanted = {(d.cluster, d.service) for d in touched_dialogues}
    pending = {k: {'history': v} for k, v in addresses.items() if k[:2] in wanted}
    edits = {}
    for frame, _, _, prefix, _, _, d, _ in NATIVE.SCREEN.model_records(
            touched_dialogues, pending, models.reader, models.calibration):
        key = frame.key
        if key in claimed:
            edits[key] = edit_frame(d, prefix, addresses[key], claimed[key], runtime, models, original[key])
    if pending or edits.keys() != claimed.keys():
        raise ValueError('The public cabin claims did not reproduce at all touched frames')
    packets = [{'key': key, 'arms': arms, 'cabin_updates': edits.get(key, {})} for key, arms in original.items()]
    return packets, {'claim_keys': sorted(claimed), 'changed_frames': [key for key, variants in edits.items()
                    if any(after != original[key][m] for m, after in variants.items())]}


def contrast(ids, scores, controls, family):
    report = gate.comparisons([{'key': [key[0]], 'endpoints': 0} for key in ids],
                              np.asarray(scores)[:, :, None],
                              {'metrics': ['state'], 'controls': controls}, family)['state']
    table = np.asarray(scores)
    for at, control in enumerate(controls, 1):
        differences = table[:, 0]-table[:, at]
        report['comparisons'][control]['win_tie_loss'] = [
            int((differences>1e-12).sum()), int((np.abs(differences)<=1e-12).sum()),
            int((differences<-1e-12).sum())]
    return report


def score(packets, roster, dialogues, protocol):
    methods = tuple(protocol['rules']['official']['controls'])
    narrow = (REFERENCE, *UPDATES.PEERS)
    ported = {tuple(r['key']): {**r['arms'], **r['cabin_updates'], REFERENCE: r['arms'][CANDIDATE]} for r in packets}
    selected = defaultdict(dict)
    for (key, service, turn), f in roster.items():
        selected[key][service, turn] = f['addresses']
    references = gate.scoring.sgd_frames(dialogues, selected)
    if references.keys() != ported.keys():
        raise ValueError('Native gold keys did not match the completed predictions')
    locked = [{'native_id': key, 'origin': ['sgd-development', key],
               'frames': [roster[key, s, t] for s, t in choices]} for key, choices in selected.items()]
    rule = {**protocol['rules']['official'], 'controls': [REFERENCE, *methods]}
    _, raw = gate.pair_rows('archived_multi_service_development', locked,
                            [{'key': key, 'arms': block} for key, block in ported.items()], rule, references, ())
    ordered = list(roster)
    if ordered != list(gate.locked_frames(locked)):
        raise ValueError('The paired score order differs from the original service/frame order')
    groups = {'all': ordered, 'flights': [k for k in ordered if k[1].startswith('Flights_')]}
    comparisons = {(group, scenario): (REFERENCE, *methods) if scenario == 'iid25' else narrow
                   for group in groups for scenario in NOISE.SCENARIOS}
    family = gate.intake.read(PARENT/'development.json')['family']+sum(map(len, comparisons.values()))
    detailed, summaries = [], {}
    for channel, (rate, kind) in NOISE.SCENARIOS.items():
        controls = comparisons['all', channel]
        selected_methods = (CANDIDATE, *controls)
        values = {key: [NOISE.arm_score(references[key], key, ported[key][m], m, rate, kind) for m in selected_methods]
                  for key in ordered}
        if channel == 'iid25':
            expected = np.asarray([[value['expected'] for value in values[key]] for key in ordered])
            np.testing.assert_allclose(expected, raw[:, :, 0], rtol=0., atol=1e-12)
        for group, keys in groups.items():
            scores = [[v['expected'] for v in values[key]] for key in keys]
            summaries.setdefault(group, {})[channel] = contrast(keys, scores, controls, family)
        detailed.append({'channel': channel, 'methods': selected_methods,
                         'records': [{'key': key, 'expected': [v['expected'] for v in values[key]],
                                      'seed_correct': [v['seeds'] for v in values[key]]} for key in ordered]})
    return summaries, detailed, family


def run(data, output):
    freeze = gate.intake.read(PARENT/'freeze.json')
    if (freeze['selected'] != VARIANT or freeze['policy'] != sha(cabin.__file__)
            or freeze['source'] != sha(parent.__file__)
            or freeze['trace'] != sha(PARENT/'training.jsonl.gz') or freeze['read_budget'] != 1):
        raise ValueError('The selected cabin rule differs from the fixed training screen')
    protocol = gate.pinned_protocol(sgd_candidate=SGD_MODE)
    roster, dialogues, assets = menu(data)
    models = NATIVE.load_models(data)
    packets, edits = replay(roster, dialogues, models, protocol['sgd_prediction']['quantity_revision'])
    print(len(packets), 'multi-service development frames replayed', edits, flush=True)
    output.mkdir()
    predictions = output/'predictions.jsonl.gz'
    parent.STUDY.ORIG.dump(predictions, packets)
    summary, detailed, family = score(packets, roster, dialogues, protocol)
    trace = output/'per-frame-noise.jsonl.gz'
    parent.STUDY.ORIG.dump(trace, detailed)
    atomic_json(output/'development.json', {'source': sha(__file__), 'stage': 'archived_multi_service_development',
        'admitted_rule': sha(PARENT/'freeze.json'), 'pinned_protocol': protocol, 'read_budget': 1, 'assets': assets,
        'predictions': sha(predictions), 'trace': sha(trace), 'frames': len(roster), 'dialogues': len({key[0] for key in roster}),
        'family': family, 'edits': edits, 'comparisons': summary})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
