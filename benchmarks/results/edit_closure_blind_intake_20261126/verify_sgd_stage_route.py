"""Verify stage-aware one-read switches and rational comparison scores."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiments.io import atomic_json, sha
from . import sgd_stage_route_replay as replay
from . import verify_sgd_room_ownership as exact
from .verify_sgd_room_route import certify


previous, require, read = replay.previous, exact.require, exact.read


def payoff(table, observed, gold):
    hits = {y: int(state == gold) for y, state in table.items()}
    return hits[observed], sum(hits.values()), hits[2+(observed-1) % len(hits)], len(hits)


def training(path, freeze):
    trace = replay.PARENT / 'training.jsonl.gz'
    require(freeze['training_parent'] == sha(trace), 'The training carrier evidence changed')
    parent = {tuple(row['key']): row for row in previous.load(trace)}
    counts = {m: Counter() for m in replay.MODES}
    addresses, frames = 0, 0
    for row in previous.load(path / 'training.jsonl.gz'):
        before = parent.pop(tuple(row['key']))
        require(row['history'] == before['history'] and row['choices'][replay.BASE] == before['choices'][replay.BASE]
                and all(v == before['scores']['witnessed_read'] for v in row['scores'].values()),
                'A selector changed the original training response tables')
        frames += 1
        addresses += len(row['history'])
        for mode, q in row['choices'].items():
            require(0 <= q < len(row['history']), 'A chosen training address is illegal')
            if mode in replay.MODES and q != row['choices'][replay.BASE]:
                counts[mode]['switches'] += 1
                counts[mode]['terminal_correct'] += row['evidence_checks'][mode]['terminal']
    require(not parent, 'The original train roster was not fully replayed')
    return {'frames': frames, 'legal_addresses': addresses, 'switched': counts}


def development(data, path, margin):
    roster, dialogues, _ = previous.native.menu(data)
    by_id = {(d.cluster, d.service): d for d in dialogues}
    parent = {tuple(r['key']): replay.parent_arms(r) for r in previous.load(replay.PARENT / 'predictions.jsonl.gz')}
    frontier_trace = replay.ROOT / 'sgd-multiservice-address-oracle-20261201' / 'addresses.jsonl.gz'
    frontier = {tuple(r['key']): r for r in previous.load(frontier_trace)}
    evidence = {m: Counter() for m in replay.MODES}
    points = {m: {} for m in replay.MODES}
    repairs, regressions = {m: [] for m in replay.MODES}, {m: [] for m in replay.MODES}
    method_names = replay.CANDIDATE, *replay.CONTROLS
    addresses, eligible = 0, 0
    for row in previous.load(path / 'predictions.jsonl.gz'):
        key, arms, route = tuple(row['key']), row['fixed'], row['route']
        require(arms == parent.pop(key), 'A fixed selection or reference table changed')
        d, history = by_id[key[:2]], roster[key]['addresses']
        dims = tuple(map(len, d.domains))
        target = d.turns[key[-1]].reference
        incumbent = history.index(arms[replay.CANDIDATE]['reads'][0])
        actual = {(i, t): d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in history}
        tables, claims, receipts = [], {}, {}
        if route:
            eligible += 1
            visible = replay.NATIVE.witness.shared.previous.masked(d, key[-1])
            claims, receipts = replay.policy.evidence(visible, key[-1], history)
            serialized = {m: {str(i): v for i, v in fact.items()} for m, fact in claims.items()}
            require(route['facts'] == serialized, 'A verified terminal constraint changed')
            tables = [exact.branches(arm, addr, dims) for arm, addr in zip(route['tables'], history, strict=True)]
            saved = frontier[key]['payoff'][replay.oracle.FROZEN]
            for tab, addr, prior in zip(tables, history, saved, strict=True):
                require(payoff(tab, actual[tuple(addr)], target) == tuple(prior), 'An original diagnostic address payoff changed')
                addresses += 1
        original = {**arms, replay.REFERENCE: arms[replay.CANDIDATE]}
        for m in replay.MODES:
            q = route['choices'][m] if route else incumbent
            if route:
                fact = claims.get(m, {})
                used = receipts.get(m, {})
                terminal_correct = bool(fact) and all(target[i] == v for i, v in fact.items())
                proof = [[list(a), v, actual[a] == v] for a, v in sorted(used.items())]
                require(route['evidence_checks'][m] == {'terminal': terminal_correct, 'receipts': proof}, 'An evidence check is wrong')
                evidence[m]['terminal_proposals'] += int(bool(fact))
                evidence[m]['terminal_correct'] += int(terminal_correct)
                evidence[m]['receipt_proposals'] += len(proof)
                evidence[m]['receipt_correct'] += sum(v[2] for v in proof)
                if q != incumbent:
                    pair = tuple(history[incumbent]), tuple(history[q])
                    certify(tables[incumbent], tables[q], pair, fact, used, margin)
                    evidence[m]['switches'] += 1
                    evidence[m]['switches_with_correct_terminal_and_used_receipts'] += int(
                        terminal_correct and all(actual[a] == used[a] for a in pair if a in used))
            selected = route['tables'][q] if route else original[replay.CANDIDATE]
            methods = {**original, replay.CANDIDATE: selected}
            values = []
            for name in method_names:
                arm = methods[name]
                address, = arm['reads']
                values.append(payoff(exact.branches(arm, address, dims), actual[tuple(address)], target))
            diff = values[0][0] - values[1][0]
            if diff > 0:
                repairs[m].append(key)
            if diff < 0:
                regressions[m].append(key)
            points[m][key] = values
    require(not parent, 'Some development rows were skipped')
    return points, evidence, eligible, addresses, repairs, regressions


def verify_scores(path, report, points):
    pending = {(m, c) for m in replay.MODES for c in exact.CHANNELS}
    checks = 0
    for block in previous.load(path / 'paired.jsonl.gz'):
        m, channel = block['mode'], block['channel']
        pending.remove((m, channel))
        require(tuple(block['methods']) == (replay.CANDIDATE, *replay.CONTROLS), 'A comparator was replaced')
        vector = {}
        for row in block['values']:
            key = tuple(row['key'])
            vector[key] = [exact.expected(p, channel) for p in points[m][key]]
            require(all(abs(float(x)-y) < 1e-12 for x, y in zip(vector[key], row['points'], strict=True)),
                    'A frame score differs from the exact calculation')
        require(vector.keys() == points[m].keys(), 'A paired frame is missing')
        for group, result in report['comparisons'].items():
            record = result[m][channel]
            keys = [key for key in vector if group == 'all' or replay.family(key[1]) == group]
            new = [vector[k][0] for k in keys]
            require(len(keys) == record['denominator'] and abs(float(100*sum(new)/len(keys))-record['candidate_pct']) < 1e-9,
                    'The paired denominator or candidate score is wrong')
            for i, control in enumerate(replay.CONTROLS, 1):
                event = record['comparisons'][control]
                delta = [value-vector[key][i] for key, value in zip(keys, new, strict=True)]
                require(abs(float(100*sum(delta)/len(keys))-event['delta_pp']) < 1e-9
                        and [sum(x > 0 for x in delta), sum(x == 0 for x in delta), sum(x < 0 for x in delta)] == event['win_tie_loss']
                        and event['passed'] == (event['ci_pp'][0] > 0), 'A reported contrast or threshold verdict differs')
                checks += 1
    require(not pending and report['family'] == read(replay.PARENT / 'development.json')['family'] + checks,
            'The correction family or replays changed')
    return checks


def verify(data, first, second, output):
    digests = {f: sha(first / f) for f in exact.FILES}
    require(digests == {f: sha(second / f) for f in exact.FILES}, 'Independent replays differ')
    freeze, report = [read(first / f) for f in ('freeze.json', 'development.json')]
    for obj in (freeze, report):
        require(obj['source'] == sha(replay.__file__) and obj['policy'] == sha(replay.policy.__file__)
                and obj['read_budget'] == 1, 'The implementation or read budget changed')
    require(freeze['trace'] == digests['training.jsonl.gz'] and report['freeze'] == digests['freeze.json']
            and report['predictions'] == digests['predictions.jsonl.gz'] and report['paired_trace'] == digests['paired.jsonl.gz']
            and report['parent_predictions'] == sha(replay.PARENT / 'predictions.jsonl.gz'), 'The artifact chain changed')
    train = training(first, freeze)
    points, evidence, eligible, addresses, repairs, regressions = development(data, first, Fraction(str(freeze['margin'])))
    checks = verify_scores(first, report, points)
    for m in replay.MODES:
        require(report['route_changes'][m] == {'switched': evidence[m]['switches'], 'clean_repairs': len(repairs[m]),
                                              'clean_regressions': len(regressions[m])}, 'The route summary disagrees')
    atomic_json(output, {'verifier': sha(__file__), 'artifacts': digests, 'training': train, 'eligible_development': eligible,
                         'reproduced_all_address_payoffs': addresses, 'development_evidence': evidence,
                         'comparison_point_differences': checks, 'repair_keys': repairs, 'regression_keys': regressions})
    print(f'Verified {addresses} historical address payoffs and {checks} paired point differences.', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'first', 'second', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.first, args.second, args.output)
