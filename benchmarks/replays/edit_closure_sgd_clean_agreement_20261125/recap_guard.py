"""Replay the conservative public recap guard and recount the saved response scores."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json

import joblib
import numpy as np

from benchmarks.edit_closure_dialogue import TOKEN, mentions
from benchmarks.replays.edit_closure_sgd_clean_agreement_20261125 import audit, historical
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


METHOD = 'clean_agreement'
DEV_CONTROLS = ('ec2', 'independent_address', 'mi_address')


def expand_support(visible, slot, stamp, support):
    """Keep explicit alternatives in the preceding system turn in scope."""
    if not stamp or not support.any():
        return support
    words = tuple(TOKEN.findall(visible.turns[stamp-1].system.casefold()))
    alternatives = np.fromiter((bool(mentions(words, value)) for value in visible.domains[slot][2:]), dtype=bool)
    return support | alternatives


def public_choice(visible, prefix, fixed, baseline):
    _, _, picks, supports, _, eligible, constants, change = audit.public_decisions(visible, prefix, fixed, baseline)
    widened = [expand_support(visible, slot, stamp, mask)
               for (slot, (stamp, *_)), mask in zip(prefix.anchors, supports, strict=True)]
    state = constants[baseline]
    if state is None or audit.rule.common_clean_state(picks[baseline], widened[baseline]) != state:
        return baseline, widened
    agreeing = [q for q in eligible if audit.rule.common_clean_state(picks[q], widened[q]) == state]
    best = max(agreeing, key=lambda q: (change[q, state], q == baseline, -q))
    return (best if change[best, state] > audit.forecast.MARGIN else baseline), widened


def score(dialogue, prefix, fixed, archived, anchor, *, probe=False):
    baseline = anchor['current']
    assert archived['key'] == anchor['key'] == [prefix.cluster, prefix.service, prefix.turn]
    assert archived['history'] == anchor['history'] == [[s, t] for s, (t, *_) in prefix.anchors]
    assert archived['addresses']['ec2'] == baseline
    scrub = audit.CAL.shared.previous.masked
    visible = scrub(dialogue, prefix.turn)
    choice, widened = public_choice(visible, prefix, fixed, baseline)
    if probe:
        altered = replace(dialogue, turns=tuple(
            replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call, 'masked')) for t in dialogue.turns))
        repeated, repeated_support = public_choice(scrub(altered, prefix.turn), prefix, fixed, baseline)
        assert repeated == choice
        for a, b in zip(widened, repeated_support, strict=True):
            np.testing.assert_array_equal(a, b)
    values = []
    for q, (actual, hits, _) in enumerate(anchor['evidence']):
        slot, stamp = archived['history'][q]
        raw = dialogue.turns[stamp].earlier_call[dialogue.slots[slot]]
        assert dialogue.domains[slot].index(raw)-2 == actual
        noise = sum(hits)/len(hits)
        values.append((.75*hits[actual]+.25*noise, hits[actual], noise))
    for name, q in archived['addresses'].items():
        np.testing.assert_allclose(values[q], [archived[field][name] for field in ('scores', 'clean', 'noise')],
                                   rtol=0., atol=audit.EPS)
    result = {'key': archived['key'], 'history': archived['history'],
              'addresses': {**archived['addresses'], METHOD: choice}, 'previous_choice': archived['addresses'][METHOD]}
    if 'controls' in archived:
        result['controls'] = archived['controls']
    for field, value in zip(('scores', 'clean', 'noise'), values[choice], strict=True):
        result[field] = {**archived[field], METHOD: value}
    result['actual_support'] = [
        bool(not mask.any() or mask[actual])
        for mask, (actual, _, _) in zip(widened, anchor['evidence'], strict=True)]
    result['scope_size'] = [int(mask.sum()) for mask in widened]
    if result['actual_support'][choice] and result['actual_support'][baseline]:
        assert result['clean'][METHOD] == result['clean']['ec2']
    return result


def paired_rows(stream, archives, anchors, fixed):
    originals = {tuple(r['key']): r for r in archives}
    reference = {tuple(r['key']): r for r in anchors}
    rows, probes = [], 0
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        previous = originals.pop(key)
        probe = probes < 6 and previous['addresses'][METHOD] != previous['addresses']['ec2']
        rows.append(score(dialogue, prefix, fixed, previous, reference.pop(key), probe=probe))
        probes += probe
    assert not originals and not reference and probes == 6
    return rows


def development_summary(group, rows):
    baseline = np.asarray([[r['scores'][c] for c in DEV_CONTROLS] for r in rows])
    scores = np.asarray([r['scores'][METHOD] for r in rows])
    delta = scores[:, None]-baseline
    delta[np.abs(delta) < audit.EPS] = 0.
    intervals, size = audit.REPLAY.archive.intervals(rows, delta, 3*len(DEV_CONTROLS))
    edits = [r for r in rows if r['addresses'][METHOD] != r['addresses']['ec2']]
    events = {
        'switched': len(edits),
        'new_clean_errors': sum(r['clean'][METHOD] < r['clean']['ec2'] for r in edits),
        'support_violations': sum(not r['actual_support'][r['addresses'][METHOD]]
                                  or not r['actual_support'][r['addresses']['ec2']] for r in edits),
    }
    print(group, len(rows), 100*scores.mean(), events, flush=True)
    return {'frames': len(rows), 'dialogues': size, 'percent': {METHOD: float(100*scores.mean()),
            **dict(zip(DEV_CONTROLS, (100*baseline.mean(axis=0)).tolist(), strict=True))},
            'paired_pp': dict(zip(DEV_CONTROLS, intervals.tolist(), strict=True)), 'events': events}


def run(paths):
    root = artifact_path(__file__).parent
    dev = json.loads((root/'results.json').read_bytes())
    earlier = json.loads((root/'initial-results.json').read_bytes())
    assert all(earlier[k] == dev[k] for k in ('records', 'summary'))
    old = json.loads((root/'history/historical.json').read_bytes())
    lock_path = root/'history/freeze.json'
    lock = json.loads(lock_path.read_bytes())
    assert old['freeze'] == sha(lock_path) and lock['development'] == sha(root/'results.json')
    assert lock['policy'] == dev['rule'] == sha(audit.rule.__file__)
    assert lock['source'] == sha(historical.__file__) and dev['source'] == sha(audit.__file__)
    assert all(sha(audit.RESULTS/p) == digest for p, digest in lock['inputs'].items())
    stream, fixed, cut, anchor, receipts, digest = audit.load_run(paths.data)
    assert receipts == dev['inputs'] and digest == dev['data']
    rows = paired_rows(stream, dev['records'], anchor['records']['development'], fixed)
    seen = set(cut['seen_services'])
    development = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen],
                   'unseen': [r for r in rows if r['key'][1] not in seen]}
    result = {'development': {g: development_summary(g, rows) for g, rows in development.items()}}
    result['development_records'] = rows
    assert old['summary'] == historical.summarize(old['records'])
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    roster = audit.read(historical.ROSTER)
    source = audit.read(historical.SOURCE)
    rebuilt = {}
    for (group, partition), identity in zip(audit.budget.previous.screen.legacy.COHORTS.items(),
                                            reader_lock['datasets'][2:], strict=True):
        dialogues, _, receipt = audit.RANK.read_split(paths.data/partition, multi=True)
        assert receipt == identity
        keep = set(roster['roster'][group])
        raw = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in keep}
        frames = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep],
                                                           raw, reader, calibration)
        stream = ((dialogue, prefix) for _, _, _, prefix, _, _, dialogue, _ in frames)
        rebuilt[group] = paired_rows(stream, old['records'][group], anchor['records'][group], fixed)
        assert not raw
    result['historical'] = historical.summarize(rebuilt)
    result['historical_records'] = rebuilt
    atomic_json(paths.output, {**result, 'stage': 'post_error_diagnostic', 'policy': sha(__file__),
                              'development_reference': sha(root/'results.json'),
                              'historical_reference': sha(root/'history/historical.json'),
                              'bootstraps': 200_000, 'development_ci_family': 3*len(DEV_CONTROLS),
                              'historical_ci_family': historical.FAMILY, 'private_input_probes': 18})
    print('Verified archived per-response scores, freeze hashes, and 18 private-input probes.', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
