"""Screen role-specific banking closures with unchanged reads and scoring."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_bank_phase as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_itinerary_carrier_replay as study
from .sgd_missing_state_witnesses import legal_tables


BASE = study.BASE
MODES = (BASE, *policy.MODES)


def native_stream(data, split):
    release, _, digest = study.AUDIT.RANK.read_split(data/split)
    freeze = study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])
    if digest != freeze['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The SGD release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    return study.AUDIT.CAL.shared.previous.frame_rows([d for d in release if d.service.startswith('Banks_')],
                                                     reader, calibration)


def inspect(data, part, rows, runtime, fixed):
    split, _, (_, before, composed) = study.SCOPE.read_input(part)
    banks = {tuple(r['key']): r for r in rows if r['key'][1].startswith('Banks_')}
    for row in rows:
        source = row['scores'][BASE]
        row['scores'].update(dict.fromkeys(policy.MODES, source))
        absent = row['unreachable'][BASE]
        row['unreachable'].update(dict.fromkeys(policy.MODES, absent))
        row['evidence'] = {m: {'claims': 0, 'conflicts': 0, 'changed_responses': 0} for m in policy.MODES}
    for dialogue, prefix in native_stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = banks.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        edits = policy.proposals(visible, prefix.turn, prefix.posterior)
        if not any(edits.values()):
            continue
        if edits != policy.proposals(dialogue, prefix.turn, prefix.posterior):
            raise ValueError(f'A public banking phase read a hidden value at {key}')
        history = row['history']
        tables = list(legal_tables(visible, prefix, fixed, runtime, history))
        dims = tuple(map(len, dialogue.domains))
        grid = state_grid(dims)
        cues = composed[key]
        protected = study.ORIG.previous.cue(cues, 'carrier') | study.ORIG.previous.cue(cues, 'preference')
        target, observed = study.AUDIT.RANK.factual(dialogue, prefix)
        answer = np.ravel_multi_index(target, dims)
        outputs = {m: [] for m in MODES}
        for q, native in tables:
            initial = np.asarray(before[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
            current = np.ravel_multi_index(native.T, dims)
            paid = history[q][0]
            outputs[BASE].append(current)
            for name, claims in edits.items():
                revised = policy.apply(initial, current, grid, paid, protected, claims)
                delta = grid[revised] != native
                if delta[:, paid].any() or ((grid[revised] != grid[initial]).sum(axis=1) > 2).any():
                    raise ValueError(f'The banking closure exceeded its budget at {key}/{q}')
                if delta.any() and (len(claims) != 1 or set(np.flatnonzero(delta.any(axis=0))) != {claims[0].slot}):
                    raise ValueError(f'The banking closure wrote an unsupported field at {key}/{q}')
                outputs[name].append(revised)
        scores = {m: [study.ORIG.score(a, answer, v-2) for a, v in zip(t, observed, strict=True)]
                  for m, t in outputs.items()}
        if scores[BASE] != row['scores'][BASE]:
            raise ValueError(f'The published native decoder changed at {key}')
        row['scores'] = scores
        row['unreachable'] = {m: not any(answer in t for t in panel) for m, panel in outputs.items()}
        chosen = row['chosen']
        row['evidence'] = {m: {'claims': len(e), 'conflicts': sum(int(target[c.slot] != c.value) for c in e),
                               'changed_responses': int(np.count_nonzero(outputs[m][chosen] != outputs[BASE][chosen]))}
                           for m, e in edits.items()}
    if banks:
        raise ValueError('A banking frame disappeared from the original roster')
    return rows


def report(group, family):
    out = {}
    for mode in MODES:
        result = study.summarize(group, mode)
        result['comparisons'] = {}
        for noise in study.SCOPE.SCENARIOS:
            values = study.booking.values
            scores = np.column_stack([values(group, mode, noise), values(group, BASE, noise),
                                      *(values(group, mode, noise, p) for p in study.ORIG.PEERS)])
            result['comparisons'][noise] = gate.comparisons(group, scores[:, :, None],
                                                           {'metrics': ['state'], 'controls': study.CONTROLS}, family)['state']
        out[mode] = result
    return out


def training_address_effects(rows, mode):
    touched = []
    for row in rows:
        change = np.asarray(row['scores'][mode]) - row['scores'][BASE]
        gain = change[:, 0]
        if gain.any():
            touched.append((row, gain))
    improved = [r for r, gain in touched if gain[r['chosen']] > 0]
    selective = [r for r, gain in touched if np.ptp(gain) > 0]
    return {'changed_clean_address_frames': len(touched),
            'selected_address_improved_dialogues': len({r['key'][0] for r in improved}),
            'different_clean_address_effect_frames': len(selective),
            'different_clean_address_effect_dialogues': len({r['key'][0] for r in selective})}


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    parent = study.ROOT/'freeze.json'
    ledger = study.ROOT/'development.jsonl.gz'
    archive = study.AUDIT.read(study.ROOT/'summary.json')
    if (sha(ledger) != archive['development'] or sha(parent) != archive['freeze']
            or sha(parent) != runtime[BASE]['freeze']):
        raise ValueError('The banking screen requires the frozen booking decoder')
    _, fixed, cut, *_ = study.AUDIT.load_run(data)
    training = list(study.rows(data, 'training', runtime, ()))
    if len(training) != 5629:
        raise ValueError('The training roster changed')
    published = study.AUDIT.read(parent)
    spec = published['training'][published['selected']]
    for noise in ('clean', 'iid25'):
        measured = 100*study.booking.values(training, BASE, noise).mean()
        np.testing.assert_allclose(measured, spec[noise+'_pct'], atol=study.SCOPE.EPS, rtol=0.)
    inspect(data, 'training', training, runtime, fixed)
    folds = [{m: study.summarize([r for r in training if r['key'][1] in f['services']], m)
              for m in MODES} for f in cut['folds']]
    effects = {m: study.summarize(training, m) for m in MODES}
    admitted = [m for m in policy.MODES if effects[m]['iid25_gain_pp'] > study.SCOPE.EPS
                and not effects[m]['all_address_clean_regressions']
                and all(f[m]['iid25_gain_pp'] >= -study.SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: effects[m]['iid25_gain_pp'], default=BASE)
    output.mkdir()
    train_trace = output/'bank-training.jsonl.gz'
    study.ORIG.dump(train_trace, [r for r in training if r['key'][1].startswith('Banks_')])
    lock = output/'freeze.json'
    atomic_json(lock, {'stage': 'bank_phase_training_screen', 'source': sha(__file__), 'policy': sha(policy.__file__),
                       'parent': sha(parent), 'read_budget': 1, 'selected': selected, 'admitted': admitted,
                       'training': effects, 'folds': folds, 'bank_training': sha(train_trace),
                       'address_effects': {m: training_address_effects(training, m) for m in MODES}})
    print('training', selected, effects, flush=True)
    rows = study.SCOPE.parent.load(ledger)
    for row in rows:
        scored = row['scores'][published['selected']]
        absent = row['unreachable'][published['selected']]
        row.update(scores={BASE: scored}, unreachable={BASE: absent})
    development = inspect(data, 'development', rows, runtime, fixed)
    bank = [r for r in development if r['key'][1].startswith('Banks_')]
    if len(bank) < 2 or len(development) != 758:
        raise ValueError('The development roster changed')
    seen = set(cut['seen_services'])
    groups = {'all': development, 'bank': bank, 'unseen': [r for r in development if r['key'][1] not in seen]}
    family = archive['family'] + len(groups)*len(MODES)*len(study.SCOPE.SCENARIOS)*len(study.CONTROLS)
    results = {name: report(batch, family) for name, batch in groups.items()}
    trace = output/'development.jsonl.gz'
    study.ORIG.dump(trace, development)
    atomic_json(output/'summary.json', {'stage': 'bank_phase_archived_development', 'freeze': sha(lock), 'read_budget': 1,
                                        'input_archive': sha(ledger), 'family': family, 'development': sha(trace),
                                        'views': results})
    print('bank development', {mode: r['comparisons']['iid25']['candidate_pct']
                               for mode, r in results['bank'].items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
