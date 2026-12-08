"""Measure typed numeric commitments using the original SGD one-read protocol."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_count_commitment as rule
from benchmarks.results.edit_closure_sgd_read_persistence_20261125 import replay as parent
from experiments.io import atomic_json, sha


prior, audit, shared = parent.prior, parent.audit, parent.shared
BASE, RATE, MARGIN, EPS = parent.BASE, parent.RATE, parent.MARGIN, parent.EPS
PERSISTENCE = 'edit_closure_sgd_read_persistence_20261125/run'
CONTROLS = (*parent.CONTROLS, 'persistence_guard')


def training(paths, output):
    reader_file = audit.RESULTS/audit.INPUTS['reader']
    freeze = audit.read(audit.INPUTS['reader_freeze'])
    assert freeze['model'] == sha(reader_file)
    reader = joblib.load(reader_file)
    calibration = audit.read(audit.INPUTS['calibration'])
    dialogues, _, digest = audit.RANK.read_split(paths.data/'train')
    assert digest == freeze['datasets'][0]
    records, roster, n = [], [], 0
    for dialogue, prefix in shared.frame_rows(dialogues, reader, calibration):
        visible = shared.masked(dialogue, prefix.turn)
        terminal, history = rule.trace(visible, prefix.turn)
        # Determine the public candidate bindings before accessing any gold slot or log value.
        evidence = [[history[stamp][mode].get(slot) for slot, (stamp, *_) in prefix.anchors] for mode in range(2)]
        answer, observations = audit.RANK.factual(dialogue, prefix)
        roster.append([prefix.cluster, prefix.service, prefix.turn])
        n += len(observations)
        records.append({'key': roster[-1], 'terminal': [[[slot, int(value == answer[slot])] for slot, value in variant.items()]
                                                         for variant in terminal],
                        'history': [[[q, int(value == y)] for q, (value, y) in enumerate(zip(variant, observations, strict=True))
                                     if value is not None] for variant in evidence], 'addresses': len(observations)})
    previous = audit.read(parent.TRAIN)
    assert roster == [r['key'] for r in previous['records']] and len(records) == 5629 and n == 12953
    aggregate = count_training(records)
    print('Training public count evidence', aggregate['all'], flush=True)
    atomic_json(output, {'records': records, 'summary': aggregate, 'dataset': digest, 'addresses': n,
                         'source': sha(__file__), 'rule': sha(rule.__file__), 'reference': sha(audit.RESULTS/parent.TRAIN)})


def count_training(records):
    groups = {'all': records}
    for service in sorted({r['key'][1] for r in records}):
        groups[service] = [r for r in records if r['key'][1] == service]
    result = {}
    for scope, rows in groups.items():
        result[scope] = {}
        for stage in ('terminal', 'history'):
            out = {}
            for i, mode in enumerate(('confirmed', 'literal')):
                bindings = [r[stage][i] for r in rows]
                out[mode] = {'bindings': sum(len(slice_) for slice_ in bindings), 'errors': sum(1-v for b in bindings for _, v in b),
                             'frames': sum(bool(slice_) for slice_ in bindings), 'error_frames': sum(any(not v for _, v in b) for b in bindings)}
            result[scope][stage] = out
    return result


def public(visible, prefix, fixed, archive):
    states, scope, supports, tables, previous, old, guard = prior.decisions(visible, prefix, fixed, archive['addresses'])
    assert guard == archive['allowed_by_guard'] and old[prior.rule.MODES[-1]] == archive['addresses'][prior.rule.MODES[-1]]
    np.testing.assert_array_equal(previous, archive['forecast'])
    frozen, shape, _, _ = fixed
    terminal, history = rule.trace(visible, prefix.turn)
    laws = []
    for menu in audit.budget.decode.branches(visible, prefix, frozen, shape):
        np.testing.assert_array_equal(menu.states, states)
        product = audit.CAL.energy.independent(menu.prior, states, tuple(map(len, visible.domains)))
        laws.append((menu.noisy_joint/menu.prior, menu.prior, product))
    selected, evidence = rule.decisions(states, scope, supports, tables, laws, prefix.anchors, terminal, history,
                                        archive['addresses'][BASE], guard, RATE, MARGIN)
    return states, scope, supports, tables, selected, evidence, terminal, history


def outcomes_fingerprint(result):
    states, scope, support, tables, chosen, prepared, terminal, history = result
    panes = (states, scope, *support, *tables, *(x for mask, supports, guard, gain in prepared for x in (mask, *supports, guard, gain)))
    return panes, (chosen, terminal, history)


def eval_frame(dialogue, prefix, archive, lineage, fixed, probe):
    assert archive['key'] == lineage['key'] == [prefix.cluster, prefix.service, prefix.turn]
    history = [[slot, stamp] for slot, (stamp, *_) in prefix.anchors]
    assert history == archive['history'] == lineage['history'] and all(stamp <= prefix.turn for _, stamp in history)
    result = public(shared.masked(dialogue, prefix.turn), prefix, fixed, archive)
    states, scope, support, tables, chosen, evidence, terminal, _ = result
    assert [t.tolist() for t in tables] == archive['tables']
    if probe:
        hidden = replace(dialogue, turns=tuple(replace(t, earlier_call=dict.fromkeys(t.earlier_call, '<masked>'), reference=())
                                               for t in dialogue.turns))
        planes, literals = outcomes_fingerprint(result)
        compare, signatures = outcomes_fingerprint(public(shared.masked(hidden, prefix.turn), prefix, fixed, archive))
        assert literals == signatures
        for x, y in zip(planes, compare, strict=True):
            np.testing.assert_array_equal(x, y)
    truth, readings = audit.RANK.factual(dialogue, prefix)
    observed = [v-2 for v in readings]
    target, = np.flatnonzero((states == truth).all(axis=1))
    assert observed == archive['observed'] and target == archive['target'] and bool(scope[target]) == archive['target_in_scope']
    rewards = [prior.effective_score(table, target, response) for table, response in zip(tables, observed, strict=True)]
    np.testing.assert_allclose(rewards, archive['returns'], atol=EPS, rtol=0.)
    scores, clean, noise, addresses = (lineage[k].copy() for k in ('scores', 'clean', 'noise', 'addresses'))
    measurements = {}
    covered = [bool(not m.any() or m[y]) for m, y in zip(support, observed, strict=True)]
    for name, (mask, supports, guard, gain) in zip(rule.MODES, evidence, strict=True):
        q = chosen[name]
        addresses[name] = q
        scores[name], clean[name], noise[name] = rewards[q]
        measurements[name] = {'guard': guard, 'gain': gain.tolist(), 'public_state_count': int(mask.sum()),
                              'truth_in_scope': bool(mask[target]), 'support': [np.flatnonzero(s).tolist() for s in supports],
                              'covered': [bool(not m.any() or m[y]) for m, y in zip(supports, observed, strict=True)]}
    return {'key': archive['key'], 'history': history, 'scores': scores, 'clean': clean, 'noise': noise, 'addresses': addresses,
            'old_scope_size': int(scope.sum()), 'old_truth_in_scope': bool(scope[target]), 'old_covered': covered,
            'old_guard': archive['allowed_by_guard'], 'terminal': terminal, 'measurements': measurements, 'probe': probe}


def summarize(groups, existing):
    comparisons = [(m, c) for m in rule.MODES for c in CONTROLS]
    family = existing + len(groups)*len(comparisons)
    out = {}
    for name, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*rule.MODES, *CONTROLS)}
        differences = np.column_stack([scores[m]-scores[c] for m, c in comparisons])
        differences[np.abs(differences) < EPS] = 0.
        intervals, n = audit.REPLAY.archive.intervals(rows, differences, family)
        addresses = {m: {'switches': sum(r['addresses'][m] != r['addresses'][BASE] for r in rows),
                         'switches_beyond_old_guard': sum(not r['old_guard'][r['addresses'][m]] for r in rows),
                         'clean_repairs': sum(r['clean'][m] > r['clean'][BASE] for r in rows),
                         'clean_losses': sum(r['clean'][m] < r['clean'][BASE] for r in rows),
                         'lost_scope_target': sum(r['old_truth_in_scope'] and not r['measurements'][m]['truth_in_scope'] for r in rows),
                         'lost_read_support': sum(a and not b for r in rows for a, b in
                                                  zip(r['old_covered'], r['measurements'][m]['covered'], strict=True)),
                         'newly_eligible_return_repairs': sum(not r['old_guard'][r['addresses'][m]] and r['clean'][m] > r['clean'][BASE]
                                                              for r in rows),
                         'newly_eligible_return_losses': sum(not r['old_guard'][r['addresses'][m]] and r['clean'][m] < r['clean'][BASE]
                                                             for r in rows)} for m in rule.MODES}
        percentage = {m: float(100.*s.mean()) for m, s in scores.items()}
        out[name] = {'frames': len(rows), 'dialogues': n, 'percent': percentage, 'events': addresses,
                     'paired_pp': {f'{m}/{c}': limits.tolist() for (m, c), limits in zip(comparisons, intervals, strict=True)}}
        print(name, percentage, addresses, flush=True)
    return family, out


def run(paths):
    paths.output.mkdir()
    train_file = paths.output/'training-audit.json'
    training(paths, train_file)
    stream, fixed, split, _, inputs, digest = audit.load_run(paths.data)
    folders = (parent.PARENT, PERSISTENCE)
    locks = [audit.RESULTS/folder/'freeze.json' for folder in folders]
    source_paths = [audit.RESULTS/folder/'development.json' for folder in folders]
    old, fitted = map(audit.read, locks)
    for lock, path in zip((old, fitted), source_paths, strict=True):
        assert lock['one_read'] == 1 and lock['margin'] == MARGIN and lock['rate'] == RATE and lock['development'] == sha(path)
    assert fitted['parent'] == sha(source_paths[0]) and fitted['input_models'] == inputs and fitted['dataset'] == digest
    older, current = map(audit.read, source_paths)
    sources = [{tuple(row['key']): row for row in artifact['records']} for artifact in (older, current)]
    rows, probes = [], 0
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        archived, latest = (index.pop(key) for index in sources)
        test = probes < 10 and any(rule.units(d))
        rows.append(eval_frame(d, p, archived, latest, fixed, test))
        probes += test
    assert len(rows) == 758 and not any(sources) and probes == 10
    seen = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen], 'unseen': [r for r in rows if r['key'][1] not in seen]}
    family, results = summarize(groups, current['family'])
    result = paths.output/'development.json'
    atomic_json(result, {'summary': results, 'records': rows, 'family': family})
    total = results['all']
    eligible = [m for m in rule.MODES if not total['events'][m]['clean_losses'] and
                all(total['paired_pp'][f'{m}/{c}'][1] > 0. for c in (BASE, *prior.BASELINES))]
    selected = max(eligible, key=lambda m: total['percent'][m]) if eligible else BASE
    atomic_json(paths.output/'freeze.json', {'source': sha(__file__), 'rule': sha(rule.__file__), 'training': sha(train_file),
                                            'development': sha(result), 'parents': [sha(path) for path in locks], 'mode': selected,
                                            'input_models': inputs, 'dataset': digest, 'margin': MARGIN, 'rate': RATE, 'one_read': 1,
                                            'stage': 'development_only'})
    print('Frozen on original development', selected, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    run(cli.parse_args())
