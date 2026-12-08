"""Replay frozen composition decisions under the original six SGD noise scenarios."""

from argparse import ArgumentParser
from gzip import GzipFile
import json
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_sgd_noise as noise
from benchmarks.edit_closure_fresh_dialogue_scores import SgdFrame
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_preference_scope_20261127 import compose
from experiments.io import atomic_binary, atomic_json, sha


AUDIT, SCAN, ALLOCATION = compose.AUDIT, compose.SCAN, compose.replay.ALLOCATION
CAMPAIGN = Path(compose.__file__).resolve().parent
COMPOSITION = CAMPAIGN/'composition.json'
BASE, PEERS = compose.BASE, compose.PEERS
SELF = ('original', 'carrier', 'preference', 'combined')
LEGACY = tuple(f'legacy_{arm}' for arm in noise.MATCHED)
CONTROLS = (*SELF[:-1], *PEERS, *LEGACY)
RATES = tuple(sorted({r for r, _ in noise.SCENARIOS.values()}))


def cue(packet, name):
    return {int(i): v for i, v in packet[name].items()}


def arm(states, history, q, table, domain):
    address = history[q]
    if len(table) != len(domain[address[0]])-2 or np.any((table < 0) | (table >= len(states))):
        raise ValueError('An SGD response table changed its reportable alphabet or closed state space')
    grouped = {}
    for y, idx in enumerate(table, 2):
        grouped.setdefault(int(idx), []).append(y)
    return {'reads': [address], 'branches': [{'responses': values, 'state': list(map(int, states[idx]))}
                                             for idx, values in grouped.items()]}


def fixed_plans(d, prefix, frozen, archived, record, source, old_mode):
    visible = SCAN.shared.masked(d, prefix.turn)
    carrier = compose.CARRIER.policy.carrier_evidence(visible, prefix.turn)['committed_replace']
    preference = compose.replay.policy.preference_edits(visible, prefix.turn)['fill_blank']
    if carrier != cue(record, 'carrier_patch') or preference != cue(record, 'preference_patch'):
        raise ValueError('The frozen public edit evidence changed')
    states, _, _, addresses, history, _, replay = ALLOCATION.public(visible, prefix, frozen, archived)
    if addresses != record['addresses'] or history != source['history']:
        raise ValueError('An original method changed its single-read address or legal menu')
    np.testing.assert_array_equal(states, state_grid(tuple(map(len, d.domains))))
    original = {a: replay[q][old_mode][0] for a, q in addresses.items()}
    plan = {}
    for a, q in addresses.items():
        before = original[a]
        apply_carrier = compose.CARRIER.policy.write_carrier(before, states, carrier, 'committed_replace')
        apply_preference = compose.replay.policy.preference_write(before, states, preference, 'fill_blank')
        apply_both = compose.CARRIER.policy.write_carrier(apply_preference, states, carrier, 'committed_replace')
        if a in record['combined_tables']:
            np.testing.assert_array_equal(apply_both, record['combined_tables'][a])
        if a == BASE:
            for name, table in zip(SELF, (before, apply_carrier, apply_preference, apply_both), strict=True):
                plan[name] = arm(states, history, q, table, d.domains)
        else:
            plan[a] = arm(states, history, q, apply_both, d.domains)
    return plan, history, states


def public_legacy(data, dialogs):
    hasher, reader, floor, fits = noise.original_fits(data)
    prefixes = noise.original.collect(dialogs, hasher, reader)
    return {(p.cluster, p.service, p.turn): noise.original.condition(p, floor)
            for p in prefixes if len(p.anchors) >= 2}, fits


def score_row(d, prefix, fixed, archived, record, source, old_mode, legacy, fits):
    key = prefix.cluster, prefix.service, prefix.turn
    plan, history, states = fixed_plans(d, prefix, fixed, archived, record, source, old_mode)
    if [[slot, t] for slot, (t, *_) in legacy.anchors] != history:
        raise ValueError('The legacy and matched counterparts must use the same legal field menu')
    legacy_plans = {str(rate): {f'legacy_{name}': choice for name, choice in noise.original_arms(legacy, rate, fits).items()}
                    for rate in RATES}

    # No reference state or factual history value is needed to compile the response tables above.
    labels, readings = AUDIT.RANK.factual(d, prefix)
    fields = dict(zip(map(tuple, history), readings, strict=True))
    if (any(stamp > key[2] or value < 2 for (_, stamp), value in fields.items()) or list(key) != record['key']
            or tuple(states[record['target']]) != labels or labels != legacy.reference or readings != legacy.fields
            or list(readings) != [i+2 for i in record['observed']]):
        raise ValueError('The archived raw label or the factual API address changed')
    frame = SgdFrame(labels, d.domains, fields)
    scores = {}
    for scenario, (rate, kind) in noise.SCENARIOS.items():
        choices = {**plan, **legacy_plans[str(rate)]}
        values = {}
        for name, selected in choices.items():
            method = 'none' if name == 'legacy_none' else name
            value = noise.arm_score(frame, key, selected, method, rate, kind)
            if method != 'none':
                address = tuple(selected['reads'][0])
                q = list(map(tuple, history)).index(address)
                clean = fields[address]
                width = len(d.domains[address[0]])
                receipts = [noise.sampled_response(address, key, clean, width, rate, kind, seed) for seed in noise.original.SEEDS]
                if receipts != [noise.original.reading(legacy, q, width, rate, kind, seed) for seed in noise.original.SEEDS]:
                    raise ValueError('A seeded response differs from the original noise implementation')
                value['received'] = receipts
            values[name] = value
        scores[scenario] = values
    for m in (*SELF, *PEERS):
        expected = record['scores'][m][BASE] if m in SELF else record['scores']['combined'][m]
        if abs(scores['iid25'][m]['expected']-expected)>1e-12:
            raise ValueError('The IID25 arm does not reproduce the frozen composition score')
    return {'key': list(key), 'menu': history, 'state': list(labels), 'clean_responses': list(readings),
            'domains': d.domains, 'fixed': plan, 'legacy': legacy_plans, 'scenarios': scores}


def summarize(groups, family):
    comparisons = [(s, arm) for s in noise.SCENARIOS for arm in CONTROLS]
    result = {}
    for group, rows in groups.items():
        scores = {s: {m: np.asarray([r['scenarios'][s][m]['expected'] for r in rows])
                      for m in rows[0]['scenarios'][s]} for s in noise.SCENARIOS}
        diffs = np.column_stack([scores[s]['combined']-scores[s][m] for s, m in comparisons])
        diffs[np.abs(diffs)<1e-12] = 0.
        intervals, dialogues = AUDIT.REPLAY.archive.intervals(rows, diffs, family)
        summary = {}
        for scenario in noise.SCENARIOS:
            counts = {}
            for m, expected in scores[scenario].items():
                seeds = np.asarray([r['scenarios'][scenario][m]['seeds'] for r in rows])
                changed = np.asarray([r['scenarios'][scenario][m]['changed'] for r in rows])
                counts[m] = {'accuracy_pct': 100*float(expected.mean()), 'seed_correct': seeds.sum(axis=0).tolist(),
                             'seed_changed': changed.sum(axis=0).tolist()}
            summary[scenario] = {'arms': counts, 'comparisons': {}}
        for (s, m), band, difference in zip(comparisons, intervals, diffs.T, strict=True):
            delta, low, high = band.tolist()
            verdict = 'win' if low>0 else 'loss' if high<0 else 'tie' if delta==low==high==0 else 'inconclusive'
            summary[s]['comparisons'][m] = {'paired_pp': [delta, low, high], 'verdict': verdict,
                                           'better_frames': int(np.count_nonzero(difference>0)),
                                           'worse_frames': int(np.count_nonzero(difference<0))}
        result[group] = {'frames': len(rows), 'dialogues': dialogues, 'scenarios': summary}
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    prior = AUDIT.read(COMPOSITION)
    if (prior['source'], prior['carrier'], prior['preference'], prior['one_read'], prior['rate']) != (
            sha(compose.__file__), sha(compose.replay.PRIOR/'development.json'), sha(CAMPAIGN/'run/development.json'), 1, .25):
        raise ValueError('The composition references differ from the frozen experiment')
    args.output.mkdir()
    dialogs, _, native = noise.original.read_split(args.data/'dev')
    legacy, fits = public_legacy(args.data, dialogs)
    print(f'Original controls fitted for {len(legacy)} development frames', flush=True)
    stream, frozen, split, _, _, manifest = AUDIT.load_run(args.data)
    if manifest != native:
        raise ValueError('The matched and original controls used different development releases')
    rows = {tuple(r['key']): r for r in prior['records']}
    source = {tuple(r['key']): r for r in compose.CARRIER.parent.packet(compose.CARRIER.parent.ROOT, 'development')['records']}
    archived = {tuple(r['key']): r['addresses'] for r in AUDIT.read(SCAN.ORIGINAL/'development.json')['records']}
    old_mode = AUDIT.read(compose.CARRIER.parent.ROOT/'freeze.json')['mode']
    out = []
    for d, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        out.append(score_row(d, prefix, frozen, archived.pop(key), rows.pop(key), source.pop(key), old_mode, legacy.pop(key), fits))
        if len(out)%200 == 0:
            print(f'Replayed {len(out)} frames', flush=True)
    if rows or source or archived or legacy or len(out) != 758:
        raise ValueError('The original 758 eligible development frames were not reproduced')
    seen = set(split['seen_services'])
    groups = {'all': out, 'seen': [r for r in out if r['key'][1] in seen], 'unseen': [r for r in out if r['key'][1] not in seen]}
    if [len(x) for x in groups.values()] != [758, 413, 345]:
        raise ValueError('The original development service subsets changed')
    family = prior['family']+len(groups)*len(noise.SCENARIOS)*len(CONTROLS)
    path = args.output/'records.json.gz'
    with atomic_binary(path, replace=False) as file:
        with GzipFile(filename='', mode='wb', fileobj=file, mtime=0) as stream:
            stream.write(json.dumps({'manifest': manifest, 'records': out}, separators=(',', ':'), allow_nan=False).encode())
    atomic_json(args.output/'summary.json', {'scope': 'archived_development_fixed_decisions', 'source': sha(__file__),
                                             'composition': sha(COMPOSITION), 'original_noise': sha(noise.REFERENCE),
                                             'records': sha(path), 'seeds': noise.original.SEEDS, 'read_budget': 1,
                                             'family': family, 'groups': summarize(groups, family)})


if __name__ == '__main__':
    main()
