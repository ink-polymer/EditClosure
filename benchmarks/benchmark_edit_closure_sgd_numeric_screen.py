"""Replay slot-grounded ranking on the two previously scored SGD screening rosters."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_numeric_grounding as trial
from . import benchmark_edit_closure_sgd_refit_screen as screen
from .results.edit_closure_sgd_service_robust_20261125.verify import intervals


MODES = ('frozen', 'previous', 'user_guard', 'grounded')
TESTED = MODES[2:]
CONTROLS = (*MODES[:2], *screen.METHODS)
INPUTS = ('development', 'verification', 'previous', 'reader', 'reader_freeze', 'calibration',
          'cohorts', 'screen', 'roster', 'screen_freeze')


def train(paths, reader, calibration, reader_lock, fitted, before):
    dialogues, _, stamp = screen.read_split(paths.data/'train')
    if stamp != reader_lock['datasets'][0] or not {trial.rank.noisy.fingerprint(d) for d in dialogues} <= set(reader['fit_text']):
        raise ValueError('Frozen train input changed')
    training = []
    for dialogue, edits in trial.rank.plans(dialogues, reader['hasher'], reader['reader']):
        program = trial.rank.retention.decoder(dialogue, edits, calibration)
        training.extend((dialogue, p) for p in trial.rank.slot.snapshots(dialogue, program, calibration['floor'], history=True))
    local, pooled = trial.rank.train_relations(training), trial.robust.schema_counts(training)
    legacy, typed, receipts = trial.training_rows(training, local)
    if receipts != fitted['training'] or len(training) != reader_lock['frames'][0]:
        raise ValueError('Supervision menu roster changed before the replay')
    fixed = np.asarray(before['fits']['frozen']['weights'])
    old_text = np.asarray(before['fits']['text_evidence']['weights'])
    refit, metadata = trial.prior.fit(typed, (*range(len(trial.prior.OLD)), *trial.prior.TEXT))
    np.testing.assert_allclose(refit, fitted['fit']['weights'], rtol=0., atol=1e-12)
    if abs(metadata['objective'] - fitted['fit']['objective']) > 1e-12:
        raise ValueError('Recomputed weights differ from the development fit')
    old_tree = trial.prior.fit_tree(legacy, fixed)
    del legacy
    new_tree = trial.prior.fit_tree(typed, fixed)
    return (fixed, old_text, refit, old_tree, new_tree), local, pooled


def evaluate(row, saved, models, local, pooled, known):
    frame, _, _, prefix, _, _, dialogue, _ = row
    if list(map(list, frame.history)) != saved['history'] or any(t > prefix.turn for _, t in frame.history):
        raise ValueError('Changed the one-read address window')
    check = screen.score(row, saved['choices'])['scores']
    if set(check) != set(saved['scores']) or any(abs(check[m] - saved['scores'][m]) > 1e-12 for m in check):
        raise ValueError('A historical control did not reproduce')
    field = saved['choices']['editclosure']
    events = [e for e in trial.rank.events(dialogue, prefix) if e.field == field]
    public = trial.text_tables(dialogue, prefix.turn)
    factors, _ = trial.robust.schema_backoff(dialogue, local, pooled)
    selected = list(trial.decisions(dialogue, prefix, events, public, models, factors, dialogue.service in known))
    truth, observations = trial.rank.factual(dialogue, prefix)
    points, harm = np.zeros(len(MODES)), np.zeros(len(MODES))
    clean, mass = None, 0.
    for event, choices in zip(events, selected, strict=True):
        states = event.states[np.asarray(choices)[[0, 1, 2, 4]]]
        correct = np.all(states == truth, axis=1)
        exact = event.observed == observations[field]
        probability = trial.rank.RATE / len(events) + (1. - trial.rank.RATE) * exact
        points += probability * correct
        harm += probability * (correct < correct[0])
        mass += probability
        if exact:
            clean = correct.astype(int).tolist()
    if clean is None or abs(mass - 1.) > 1e-12:
        raise ValueError('Omitted an original response or changed its probability')
    return {'key': frame.key, 'history': frame.history, 'chosen': field, 'scores': points.tolist(), 'losses': harm.tolist(),
            'clean': clean, 'controls': check, 'control_reads': saved['choices']}


def prepare(paths):
    read = screen.read
    fitted, verified, before, lock, old_reader = map(read, (paths.development, paths.verification, paths.previous,
                                                          paths.screen_freeze, paths.reader_freeze))
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (fitted['stage'] != 'development' or fitted['source'] != sha(trial.__file__)
            or fitted['implementation'] != sha(trial.grounding.__file__) or fitted['inputs']['previous'] != inputs['previous']
            or verified['development'] != inputs['development'] or old_reader['model'] != inputs['reader']
            or before['source'] != sha(trial.prior.__file__) or lock['sources'] != screen.sources()
            or lock['inputs']['calibration'] != inputs['calibration'] or lock['inputs']['cohorts'] != inputs['cohorts']
            or lock['inputs']['older_freeze'] != inputs['reader_freeze'] or lock['datasets'] != old_reader['datasets']
            or lock['rate'] != trial.rank.RATE):
        raise ValueError('The development lock or historical protocol changed')
    for group in ('all', 'unseen'):
        if verified['results'][group]['estimates']['grounded/frozen'][1] <= 0.:
            raise ValueError('The locked candidate lacks the recorded development improvement')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'inputs': inputs, 'modes': MODES, 'controls': CONTROLS,
                         'primary': 'grounded', 'rate': trial.rank.RATE, 'stage': 'historical_diagnostic'})
    return freeze, fitted, before, lock, old_reader


def run(paths):
    freeze, fitted, before, lock, old_reader = prepare(paths)
    reader = joblib.load(paths.reader)
    calibration = screen.read(paths.calibration)
    models, local, pooled = train(paths, reader, calibration, old_reader, fitted, before)
    print('Reproduced the trained rankers before historical scoring', flush=True)
    past, roster, archived = map(screen.read, (paths.screen, paths.roster, paths.cohorts))
    if (past['freeze'] != sha(paths.screen_freeze) or past['roster'] != sha(paths.roster)
            or roster['freeze'] != past['freeze'] or archived['datasets'] != lock['datasets']):
        raise ValueError('Expected the same locked historical screen')
    known = set(fitted['reader_training_services'])
    grouped = {}
    for (group, partition), stamp in zip(screen.legacy.COHORTS.items(), lock['datasets'][2:], strict=True):
        raw, _, profiles = screen.read_split(paths.data/partition, multi=True)
        if stamp != profiles:
            raise ValueError(f'Raw dataset changed for {group}')
        keep = set(roster['roster'][group])
        records = {(r['dialogue'], r['service'], r['turn']): r for r in archived['records'][group] if r['dialogue'] in keep}
        saved = {tuple(r['key']): r for r in past['records'][group]}
        grouped[group] = [evaluate(row, saved.pop(row[0].key), models, local, pooled, known)
                          for row in screen.model_records([d for d in raw if d.cluster in keep], records, reader, calibration)]
        if saved or records or set(r['key'][0] for r in grouped[group]) != keep:
            raise ValueError(f'Changed the screening roster for {group}')
    contrasts = [(m, c) for m in TESTED for c in CONTROLS]
    family, outcomes = len(grouped) * len(contrasts), {}
    for group, rows in grouped.items():
        points = np.asarray([r['scores'] for r in rows])
        control = {**dict(zip(MODES[:2], points[:, :2].T, strict=True)),
                   **{name: np.asarray([r['controls'][name] for r in rows]) for name in screen.METHODS}}
        diff = np.column_stack([points[:, MODES.index(m)] - control[c] for m, c in contrasts])
        diff[np.abs(diff) < 1e-12] = 0.
        band, n = intervals(rows, diff, family)
        result = {'frames': len(rows), 'dialogues': n, 'percent': dict(zip(MODES, (100. * points.mean(axis=0)).tolist(), strict=True)),
                  'control_percent': {k: 100. * float(v.mean()) for k, v in control.items()},
                  'delta_lo_hi_pp': {f'{m}/{c}': b.tolist() for (m, c), b in zip(contrasts, band, strict=True)}}
        outcomes[group] = result
        print(group, result['frames'], result['percent'], result['delta_lo_hi_pp']['grounded/frozen'], flush=True)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze), 'family': family,
                 'modes': MODES, 'results': outcomes, 'records': grouped})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for field in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + field.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
