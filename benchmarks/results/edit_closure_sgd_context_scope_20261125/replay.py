"""Audit terminal-scope role corrections on the existing one-read SGD protocol."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_context_scope as rule
from benchmarks.results.edit_closure_sgd_complement_risk_20261125 import empirical, empirical_history
from experiments.io import atomic_json, sha


scan, audit = empirical.scan, empirical.audit
BASE, LITERAL, EPS, RATE, MARGIN = scan.BASE, scan.LITERAL, scan.EPS, scan.RATE, scan.MARGIN
EMPIRICAL = 'empirical_legal_bound'
SOURCE = audit.RESULTS/'edit_closure_sgd_complement_risk_20261125'
VIEWS = ((False, False), (True, False), (False, True), (True, True))
SCOPE = (LITERAL, *rule.MODES[:3])
DEV_CONTROLS = (*empirical.CONTROLS, *empirical.MODES)
HISTORY_CONTROLS = (*empirical_history.CONTROLS, *empirical.MODES)


def observed_scopes(visible, turn, states):
    return [rule.scopes(visible, turn, states, audit.evidence.witnesses, price=a, venue=b) for a, b in VIEWS]


def train_audit(data, fixed, reader, calibration):
    dialogues, _, receipt = audit.RANK.read_split(data/'train')
    old = audit.read(SOURCE/'training.json')
    assert receipt == old['dataset']
    results = []
    for d, p in scan.shared.frame_rows(dialogues, reader, calibration):
        visible = scan.shared.masked(d, p.turn)
        states, _, _, _ = audit.CAL.energy.public(visible, p, fixed[0])
        all_scopes = observed_scopes(visible, p.turn, states)
        target = d.turns[p.turn].reference
        once, = np.flatnonzero((states == target).all(axis=1))
        results.append({'key': [p.cluster, p.service, p.turn], 'cover': [[bool(g[once]) for g in pair] for pair in all_scopes],
                        'changed': [not np.array_equal(pair[1], all_scopes[0][1]) for pair in all_scopes]})
    assert len(results) == len(old['records']) == 5629
    for r, archived in zip(results, old['records'], strict=True):
        assert r['key'] == archived['key']
        assert r['cover'][0] == [archived['target'] != 2, archived['target'] == 0]
    return results


def scope_summary(grouped):
    return {g: {m: {'frames': len(rows), 'outside_original_evidence_scope': sum(not r['cover'][i][0] for r in rows),
                    'outside_count_scope': sum(not r['cover'][i][1] for r in rows),
                    'scope_changed': sum(r['changed'][i] for r in rows),
                    'truth_restored': sum(r['cover'][i][1] and not r['cover'][0][1] for r in rows),
                    'truth_newly_excluded': sum(not r['cover'][i][1] and r['cover'][0][1] for r in rows)}
                for i, m in enumerate(SCOPE)} for g, rows in grouped.items()}


def public(visible, prefix, original, archive, fixed):
    states, old_scope, supports, tables, _, _, _ = scan.prior.decisions(visible, prefix, fixed, original['addresses'])
    scopes = observed_scopes(visible, prefix.turn, states)
    np.testing.assert_array_equal(scopes[0][0], old_scope)
    base = original['addresses'][BASE]
    menus = tuple(audit.budget.decode.branches(visible, prefix, *fixed[:2]))
    joint = menus[0].prior
    product = audit.CAL.energy.independent(joint, states, tuple(map(len, visible.domains)))
    laws = [(m.noisy_joint/m.prior, joint, product) for m in menus]
    choice, guards, panel = [], [], []
    for _, mask in scopes:
        q, allowed, gain = rule.selection(states, mask, tables, supports, laws, base, MARGIN, RATE)
        choice.append(q)
        guards.append(allowed)
        panel.append(gain)
    assert choice[0] == archive['addresses'][LITERAL] and guards[0] == archive['guard']
    for ref in (LITERAL, EMPIRICAL):
        q = archive['addresses'][ref]
        choice.append(q if guards[3][q] else choice[3])
    return states, tables, scopes, choice, guards, panel


def frame(d, p, original, archive, fixed, probe):
    key = [p.cluster, p.service, p.turn]
    history = [[slot, stamp] for slot, (stamp, *_) in p.anchors]
    assert key == original['key'] == archive['key'] and history == original['history']
    assert all(stamp <= p.turn for _, stamp in history)
    states, tables, scopes, choices, guards, panels = public(scan.shared.masked(d, p.turn), p, original, archive, fixed)
    if probe:
        hidden = replace(d, turns=tuple(replace(t, earlier_call=dict.fromkeys(t.earlier_call, '<masked>'), reference=()) for t in d.turns))
        s, t, c, q, g, v = public(scan.shared.masked(hidden, p.turn), p, original, archive, fixed)
        assert q == choices and g == guards
        for x, y in zip((states, *tables, *[x for pair in scopes for x in pair], *panels),
                        (s, *t, *[x for pair in c for x in pair], *v), strict=True):
            np.testing.assert_array_equal(x, y)
    assert [t.tolist() for t in tables] == original['tables']
    truth, readings = audit.RANK.factual(d, p)
    target, = np.flatnonzero((states == truth).all(axis=1))
    assert target == original['target'] and [v-2 for v in readings] == original['observed']
    assert [bool(s[target]) for s in scopes[0]] == [archive['group'] != 2, archive['group'] == 0]
    rewards = [scan.prior.effective_score(t, target, r-2) for t, r in zip(tables, readings, strict=True)]
    np.testing.assert_allclose(rewards, original['returns'], atol=EPS, rtol=0.)
    scores, clean, noise, addr = (archive[k].copy() for k in ('scores', 'clean', 'noise', 'addresses'))
    for m, q in zip(rule.MODES, choices[1:], strict=True):
        addr[m] = q
        scores[m], clean[m], noise[m] = rewards[q]
    return {'key': key, 'history': history, 'scores': scores, 'clean': clean, 'noise': noise, 'addresses': addr, 'guard': guards,
            'gain': [a.tolist() for a in panels], 'cover': [[bool(mask[target]) for mask in pair] for pair in scopes],
            'changed': [not np.array_equal(pair[1], scopes[0][1]) for pair in scopes], 'probe': probe}


def replay(stream, original, archives, fixed, limit):
    indexed = [{tuple(r['key']): r for r in rows} for rows in (original, archives)]
    probes = 0
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        a, b = (book.pop(key) for book in indexed)
        use = probes < limit and any(x in d.slots for x in ('event_type', 'number_of_tickets', 'number_of_seats'))
        row = frame(d, p, a, b, fixed, use)
        probes += use
        yield row
    assert not any(indexed) and probes == limit


def summarize(groups, family, controls):
    pairs = [(m, c) for m in rule.MODES for c in controls]
    family += len(groups)*len(pairs)
    scopes = scope_summary(groups)
    result = {}
    for g, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*rule.MODES, *controls)}
        diff = np.column_stack([scores[m]-scores[c] for m, c in pairs])
        diff[np.abs(diff) < EPS] = 0.
        intervals, dialogues = audit.REPLAY.archive.intervals(rows, diff, family)
        effects = {}
        for m in rule.MODES:
            effects[m] = {'switches': sum(r['addresses'][m] != r['addresses'][BASE] for r in rows),
                          'clean_repairs': sum(r['clean'][m] > r['clean'][BASE] for r in rows),
                          'clean_losses': sum(r['clean'][m] < r['clean'][BASE] for r in rows),
                          'prior_clean_loss_blocked': sum(r['clean'][m] == r['clean'][BASE] > r['clean'][LITERAL] for r in rows),
                          'new_clean_losses_vs_count': sum(r['clean'][m] < r['clean'][LITERAL] for r in rows)}
        percent = {m: float(100*x.mean()) for m, x in scores.items()}
        result[g] = {'frames': len(rows), 'dialogues': dialogues, 'percent': percent, 'effects': effects, 'scope': scopes[g],
                     'paired_pp': {f'{m}/{c}': band.tolist() for (m, c), band in zip(pairs, intervals, strict=True)}}
        print(g, {m: percent[m] for m in (*rule.MODES, LITERAL, EMPIRICAL)}, effects, flush=True)
    return family, result


def run(paths):
    paths.output.mkdir()
    stream, fixed, split, _, inputs, digest = audit.load_run(paths.data)
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    training = train_audit(paths.data, fixed, reader, calibration)
    by_services = {s: [r for r in training if r['key'][1] == s] for s in sorted({r['key'][1] for r in training})}
    train = paths.output/'training-audit.json'
    stats = scope_summary({'all': training, **by_services})
    atomic_json(train, {'records': training, 'summary': stats, 'reference': sha(SOURCE/'training.json')})
    print('Original training scope', stats['all'], flush=True)
    originals = (scan.ORIGINAL/'development.json', SOURCE/'empirical-development.json')
    old, baseline = map(audit.read, originals)
    assert baseline['previous'] == sha(SOURCE/'run/freeze.json')
    development = list(replay(stream, old['records'], baseline['records'], fixed, 8))
    seen = set(split['seen_services'])
    groups = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
              'unseen': [r for r in development if r['key'][1] not in seen]}
    assert [len(rows) for rows in groups.values()] == [758, 413, 345]
    family, summary = summarize(groups, baseline['family'], DEV_CONTROLS)
    dev, freeze = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(dev, {'records': development, 'family': family, 'summary': summary})
    all_ = summary['all']
    admissible = [m for m in rule.MODES if not all_['effects'][m]['new_clean_losses_vs_count']
                  and all_['percent'][m] >= all_['percent'][LITERAL]
                  and all(all_['paired_pp'][f'{m}/{c}'][1] > 0. for c in (BASE, *scan.prior.BASELINES))]
    chosen = max(admissible, key=lambda m: all_['percent'][m]) if admissible else LITERAL
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(rule.__file__), 'training': sha(train), 'development': sha(dev),
                         'previous_dev': [sha(p) for p in originals], 'modes': rule.MODES, 'mode': chosen, 'inputs': inputs,
                         'release': digest, 'one_read': 1, 'margin': MARGIN, 'rate': RATE, 'stage': 'development_only'})
    print('Locked from development', chosen, flush=True)
    archived_history = (scan.ORIGINAL/'historical.json', SOURCE/'empirical-historical.json')
    archived, previous = map(audit.read, archived_history)
    assert previous['freeze'] == sha(SOURCE/'empirical-historical-freeze.json')
    historical = scan.count_history.historical
    roster, target = audit.read(historical.ROSTER), audit.read(historical.SOURCE)
    out = {}
    for (g, part), receipt in zip(scan.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, match = audit.RANK.read_split(paths.data/part, multi=True)
        assert match == receipt
        keep = set(roster['roster'][g])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in target['records'][g] if r['dialogue'] in keep}
        rows = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, calibration)
        out[g] = list(replay(((d, p) for _, _, _, p, _, _, d, _ in rows), archived['records'][g], previous['records'][g], fixed, 6))
        assert not truth
    assert [len(rows) for rows in out.values()] == [1004, 978]
    family, summary = summarize(out, previous['family'], HISTORY_CONTROLS)
    atomic_json(paths.output/'historical.json', {'records': out, 'summary': summary, 'family': family, 'freeze': sha(freeze),
                                               'previous': [sha(p) for p in archived_history], 'stage': 'historical_diagnostic'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for argument in ('data', 'output'):
        parser.add_argument('--'+argument, required=True, type=Path)
    run(parser.parse_args())
