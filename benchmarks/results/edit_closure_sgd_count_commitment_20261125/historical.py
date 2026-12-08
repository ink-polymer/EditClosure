"""Replay the development-frozen count policies on already scored SGD cohorts."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks.results.edit_closure_sgd_count_commitment_20261125 import replay as trial
from experiments.io import atomic_json, sha


audit, parent, prior, rule = trial.audit, trial.parent, trial.prior, trial.rule
BASE, EPS = trial.BASE, trial.EPS
historical = prior.confirmed.historical
COHORTS = audit.budget.previous.screen.legacy.COHORTS
CONTROLS = tuple(m for m in trial.CONTROLS if m != 'persistence_guard')
ARCHIVED = tuple(f'historical/{m}' for m in historical.CONTROLS)


def summarize(records, inherited):
    comparisons = [(m, baseline) for m in rule.MODES for baseline in (*CONTROLS, *ARCHIVED)]
    family = inherited+len(records)*len(comparisons)
    result = {}
    for group, rows in records.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*rule.MODES, *CONTROLS, *ARCHIVED)}
        improvements = np.column_stack([scores[m]-scores[c] for m, c in comparisons])
        improvements[np.abs(improvements) < EPS] = 0.
        bands, dialogues = audit.REPLAY.archive.intervals(rows, improvements, family)
        events = {}
        for m in rule.MODES:
            switches = [r for r in rows if r['addresses'][m] != r['addresses'][BASE]]
            gain = [r for r in switches if r['scores'][m] > r['scores'][BASE]+EPS]
            loss = [r for r in switches if r['scores'][m]+EPS < r['scores'][BASE]]
            events[m] = {'switches': len(switches), 'gains': len(gain), 'losses': len(loss),
                         'gain_dialogues': len({r['key'][0] for r in gain}), 'loss_dialogues': len({r['key'][0] for r in loss}),
                         'clean_repairs': sum(r['clean'][m] > r['clean'][BASE] for r in switches),
                         'clean_losses': sum(r['clean'][m] < r['clean'][BASE] for r in switches),
                         'past_guard_veto': sum(not r['old_guard'][r['addresses'][m]] for r in switches),
                         'added_scope_exclusions': sum(r['old_truth_in_scope'] and not r['measurements'][m]['truth_in_scope'] for r in rows)}
        percent = {m: float(100.*s.mean()) for m, s in scores.items()}
        result[group] = {'frames': len(rows), 'dialogues': dialogues, 'percent': percent, 'events': events,
                         'paired_pp': {f'{m}/{b}': limits.tolist() for (m, b), limits in zip(comparisons, bands, strict=True)}}
        print(group, {m: percent[m] for m in (*rule.MODES, BASE, *prior.BASELINES)}, events, flush=True)
    return family, result


def run(paths):
    freeze_file = paths.development/'freeze.json'
    freeze = audit.read(freeze_file)
    assert freeze['source'] == sha(trial.__file__) and freeze['rule'] == sha(rule.__file__)
    assert freeze['development'] == sha(paths.development/'development.json') and freeze['stage'] == 'development_only'
    assert freeze['one_read'] == 1 and freeze['margin'] == trial.MARGIN and freeze['rate'] == trial.RATE
    _, fixed, _, _, models, _ = audit.load_run(paths.data)
    assert models == freeze['input_models']
    roots = [audit.RESULTS/s for s in (parent.PARENT, parent.LATEST)]
    histories = [p/'historical.json' for p in roots]
    older, penalties = map(audit.read, histories)
    for saved, path in zip((older, penalties), roots, strict=True):
        assert saved['freeze'] == sha(path/'freeze.json')
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibrator = audit.read(audit.INPUTS['calibration'])
    roster, source = audit.read(historical.ROSTER), audit.read(historical.SOURCE)
    records = {}
    for (group, split), expected in zip(COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        raw, _, receipt = audit.RANK.read_split(paths.data/split, multi=True)
        assert receipt == expected
        keep = set(roster['roster'][group])
        labels = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in keep}
        frames = audit.budget.previous.screen.model_records([d for d in raw if d.cluster in keep], labels, reader, calibrator)
        indexes = [{tuple(r['key']): r for r in stored['records'][group]} for stored in (older, penalties)]
        rows, probes = [], 0
        for _, _, _, prefix, _, _, dialogue, _ in frames:
            key = prefix.cluster, prefix.service, prefix.turn
            old, archive = (index.pop(key) for index in indexes)
            probe = probes < 6 and any(rule.units(dialogue))
            row = trial.eval_frame(dialogue, prefix, old, archive, fixed, probe)
            row['scores'].update({f'historical/{m}': old['controls'][m] for m in historical.CONTROLS})
            rows.append(row)
            probes += probe
        assert not any(indexes) and not labels and probes == 6
        records[group] = rows
    assert [len(rows) for rows in records.values()] == [1004, 978]
    family, summary = summarize(records, penalties['family'])
    atomic_json(paths.output, {'records': records, 'summary': summary, 'family': family, 'freeze': sha(freeze_file),
                              'mode': freeze['mode'], 'source': sha(__file__), 'previous': [sha(p) for p in histories],
                              'stage': 'post_development_historical_diagnostic'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for argument in ('data', 'development', 'output'):
        cli.add_argument('--'+argument, required=True, type=Path)
    parsed = cli.parse_args()
    parsed.development = parsed.development.resolve()
    run(parsed)
