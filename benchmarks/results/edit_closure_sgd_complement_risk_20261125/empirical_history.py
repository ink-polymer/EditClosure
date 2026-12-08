"""Measure the development-frozen empirical variants on the already scored SGD cohorts."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks.results.edit_closure_sgd_complement_risk_20261125 import empirical as trial
from experiments.io import atomic_json, sha


audit, scan = trial.audit, trial.scan
CONTROLS = (*scan.HISTORY_CONTROLS, *scan.rule.MODES)


def evaluate(d, p, archives, fixed, model, probe):
    before, count, saved = archives
    assert before['key'] == count['key'] == saved['key'] == [p.cluster, p.service, p.turn]
    assert before['history'] == [[slot, t] for slot, (t, *_) in p.anchors] and all(t <= p.turn for _, t in before['history'])
    states, tables, group, mass, panel, modes = trial.choice(scan.shared.masked(d, p.turn), p, before, count, fixed, model)
    if probe:
        hidden = replace(d, turns=tuple(replace(t, earlier_call=dict.fromkeys(t.earlier_call, '<masked>'), reference=()) for t in d.turns))
        s, t, g, m, f, k = trial.choice(scan.shared.masked(hidden, p.turn), p, before, count, fixed, model)
        assert k == modes
        for a, b in zip((states, *tables, group, mass, panel), (s, *t, g, m, f), strict=True):
            np.testing.assert_array_equal(a, b)
    target, actual = audit.RANK.factual(d, p)
    j, = np.flatnonzero((states == target).all(axis=1))
    assert group[j] == saved['group'] and j == before['target'] and [r-2 for r in actual] == before['observed']
    rewards = [scan.prior.effective_score(table, j, r-2) for table, r in zip(tables, actual, strict=True)]
    np.testing.assert_allclose(rewards, before['returns'], atol=trial.EPS, rtol=0.)
    data = {k: saved[k].copy() for k in ('scores', 'clean', 'noise', 'addresses')}
    for m, q in modes.items():
        data['addresses'][m] = q
        data['scores'][m], data['clean'][m], data['noise'][m] = rewards[q]
    return {**data, 'key': before['key'], 'history': before['history'], 'group': saved['group'], 'guard': saved['guard'],
            'empirical': mass.tolist(), 'forecasts': panel.tolist(), 'probe': probe}


def summarize(records, inherited):
    comparisons = [(m, b) for m in trial.MODES for b in CONTROLS]
    family = inherited + len(records)*len(comparisons)
    report = {}
    for name, rows in records.items():
        vals = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*trial.MODES, *CONTROLS)}
        delta = np.column_stack([vals[m]-vals[b] for m, b in comparisons])
        delta[np.abs(delta) < trial.EPS] = 0.
        bands, dialogues = audit.REPLAY.archive.intervals(rows, delta, family)
        percent = {m: float(100*p.mean()) for m, p in vals.items()}
        events = {m: {'switches': sum(r['addresses'][m] != r['addresses'][trial.BASE] for r in rows),
                      'clean_repairs': sum(r['clean'][m] > r['clean'][trial.BASE] for r in rows),
                      'clean_losses': sum(r['clean'][m] < r['clean'][trial.BASE] for r in rows),
                      'prior_clean_losses_blocked': sum(r['clean'][trial.LITERAL] < r['clean'][trial.BASE] == r['clean'][m] for r in rows)}
                  for m in trial.MODES}
        report[name] = {'frames': len(rows), 'dialogues': dialogues, 'percent': percent, 'events': events,
                        'paired_pp': {f'{m}/{c}': bound.tolist() for (m, c), bound in zip(comparisons, bands, strict=True)}}
        print(name, {m: percent[m] for m in (*trial.MODES, trial.LITERAL)}, events, flush=True)
    return family, report


def run(paths):
    development = audit.read(paths.empirical.resolve())
    source = audit.read(paths.training.resolve())
    checked = paths.previous.resolve()
    assert development['source'] == sha(trial.__file__) and development['training'] == sha(paths.training)
    assert development['previous'] == sha(checked/'freeze.json') and development['stage'] == 'development_only'
    _, fixed, _, _, inputs, _ = audit.load_run(paths.data)
    assert inputs == source['input_models']
    model = trial.fit(source['records'])
    freeze = paths.output.with_name(paths.output.stem+'-freeze.json')
    claim = {'source': sha(__file__), 'development': sha(paths.empirical), 'training': sha(paths.training),
             'methods': trial.MODES, 'prior_candidate': trial.LITERAL, 'stage': 'historical_diagnostic',
             'one_read': 1, 'margin': scan.MARGIN, 'rate': scan.RATE}
    atomic_json(freeze, claim)
    paths_hist = [p/'historical.json' for p in (scan.ORIGINAL, scan.COUNT, checked)]
    old, count, previous = map(audit.read, paths_hist)
    assert previous['freeze'] == sha(checked/'freeze.json')
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibrator = audit.read(audit.INPUTS['calibration'])
    sources = scan.count_history.historical
    roster, target = audit.read(sources.ROSTER), audit.read(sources.SOURCE)
    groups = {}
    for (group, partition), expected in zip(scan.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, found = audit.RANK.read_split(paths.data/partition, multi=True)
        assert found == expected
        keep = set(roster['roster'][group])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in target['records'][group] if r['dialogue'] in keep}
        rows = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, calibrator)
        archives = [{tuple(r['key']): r for r in d['records'][group]} for d in (old, count, previous)]
        group_result = []
        probes = 0
        for _, _, _, p, _, _, d, _ in rows:
            k = p.cluster, p.service, p.turn
            rooted = [artifact.pop(k) for artifact in archives]
            probe = probes < 5 and bool(rooted[1]['terminal'][1])
            group_result.append(evaluate(d, p, rooted, fixed, model, probe))
            probes += probe
        assert not any(archives) and not truth and probes == 5
        groups[group] = group_result
    family, summary = summarize(groups, previous['family'])
    atomic_json(paths.output, {'records': groups, 'summary': summary, 'family': family, 'freeze': sha(freeze),
                              'archive': [sha(f) for f in paths_hist], 'stage': 'historical_diagnostic'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for k in ('data', 'training', 'empirical', 'previous', 'output'):
        parser.add_argument('--'+k, required=True, type=Path)
    run(parser.parse_args())
