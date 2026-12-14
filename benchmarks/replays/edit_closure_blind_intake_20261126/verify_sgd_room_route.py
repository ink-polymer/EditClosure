"""Check room routing by exact independent enumeration of all switched read branches."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiments.io import atomic_json, sha
from . import sgd_room_route_replay as replay
from . import verify_sgd_room_ownership as audit


require, previous, read = audit.require, replay.previous, audit.read


def score(table, outcome, target, channel):
    hits = {y: int(state == target) for y, state in table.items()}
    return audit.expected((hits[outcome], sum(hits.values()), hits[2 + (outcome-1) % len(hits)], len(hits)), channel)


def certify(old, new, addresses, claims, receipts, margin):
    compatible = {state for state in {*old.values(), *new.values()}
                  if all(state[i] == value for i, value in claims.items())}
    require(compatible, 'A route certificate has no candidate terminal')
    left = [receipts[addresses[0]]] if addresses[0] in receipts else list(old)
    right = [receipts[addresses[1]]] if addresses[1] in receipts else list(new)
    iid = []
    for scenario in audit.CHANNELS:
        for target in compatible:
            delta = min(score(new, b, target, scenario) - score(old, a, target, scenario) for a in left for b in right)
            require(delta >= 0, 'A compatible target lost accuracy under a legal response and noise channel')
            if scenario == 'iid25':
                iid.append(delta)
    require(sum(iid)/len(iid) > margin, 'The original read switch margin was bypassed')


def training(path):
    parent = {tuple(row['key']): row for row in previous.load(replay.PARENT / 'training.jsonl.gz')}
    counts = Counter()
    for row in previous.load(path / 'training.jsonl.gz'):
        before = parent.pop(tuple(row['key']))
        require(row['history'] == before['history'] and row['choices'][replay.BASE] == before['choices'][replay.BASE]
                and all(v == before['scores'][replay.policy.EDIT_MODE] for v in row['scores'].values()),
                'An acquisition-only arm changed the original training terminal scores')
        counts['frames'] += 1
        counts['legal_addresses'] += len(row['history'])
        counts['verified_receipts'] += sum(r['correct'] for r in row['receipts'])
        counts['all_receipts'] += len(row['receipts'])
    require(not parent, 'The training roster was not fully verified')
    return counts


def development(data, path, margin):
    roster, dialogues, _ = previous.native.menu(data)
    lookup = {(d.cluster, d.service): d for d in dialogues}
    parent = {tuple(r['key']): {**r['original'], **r['updates'].get(replay.policy.EDIT_MODE, {})}
              for r in previous.load(replay.PARENT / 'predictions.jsonl.gz')}
    methods = replay.CANDIDATE, *replay.CONTROLS
    points = {m: {} for m in replay.MODES}
    changed = {m: {} for m in replay.MODES}
    counts = Counter()
    for row in previous.load(path / 'predictions.jsonl.gz'):
        key, arms, route = tuple(row['key']), row['fixed'], row['route']
        require(arms == parent.pop(key), 'A shared decoder or peer address differs from the prior replay')
        d, history = lookup[key[:2]], roster[key]['addresses']
        dims = tuple(map(len, d.domains))
        gold = d.turns[key[-1]].reference
        incumbent = history.index(arms[replay.CANDIDATE]['reads'][0])
        actual = {(i, t): d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in history}
        decoded = []
        claims = receipts = {}
        if route:
            counts['eligible'] += 1
            visible = replay.NATIVE.witness.shared.previous.masked(d, key[-1])
            claims, receipts = replay.policy.evidence(visible, key[-1], history, incumbent)
            require(route['terminal_checks'] == {m: all(gold[i] == value for i, value in t.items()) for m, t in claims.items()},
                    'A recorded terminal check is incorrect')
            require(route['receipts'] == [{'address': list(q), 'code': v, 'correct': v == actual[q]} for q, v in receipts.items()],
                    'A recorded receipt check is incorrect')
            counts['verified_receipts'] += sum(v == actual[q] for q, v in receipts.items())
            counts['all_receipts'] += len(receipts)
            decoded = [audit.branches(table, address, dims) for address, table in zip(history, route['tables'], strict=True)]
        original = {**arms, replay.REFERENCE: arms[replay.CANDIDATE]}
        for mode in replay.MODES:
            q = route['choices'][mode] if route else incumbent
            if q != incumbent:
                checked = {} if mode == 'room_only' else receipts
                certify(decoded[incumbent], decoded[q], (tuple(history[incumbent]), tuple(history[q])), claims[mode], checked, margin)
                changed[mode][key] = q
            selected = route['tables'][q] if route else original[replay.CANDIDATE]
            selected_arms = {**original, replay.CANDIDATE: selected}
            vector = []
            for method in methods:
                arm = selected_arms[method]
                address, = arm['reads']
                table = audit.branches(arm, address, dims)
                y = actual[tuple(address)]
                hits = {v: int(state == gold) for v, state in table.items()}
                vector.append((hits[y], sum(hits.values()), hits[2 + (y-1) % len(hits)], len(hits)))
            points[mode][key] = vector
    require(not parent, 'Some development rows were omitted')
    return points, changed, counts


def verify(data, first, second, output):
    digests = {name: sha(first / name) for name in audit.FILES}
    require(digests == {name: sha(second / name) for name in audit.FILES}, 'Independent hash seed replays disagree')
    freeze, report = [read(first / f) for f in ('freeze.json', 'development.json')]
    for item in (freeze, report):
        require(item['source'] == sha(replay.__file__) and item['policy'] == sha(replay.policy.__file__)
                and item['read_budget'] == 1, 'The routing policy or read budget changed')
    require(freeze['trace'] == digests['training.jsonl.gz'] and report['freeze'] == digests['freeze.json']
            and report['predictions'] == digests['predictions.jsonl.gz'] and report['paired_trace'] == digests['paired.jsonl.gz'],
            'The result hash chain changed')
    require(report['parent_predictions'] == sha(replay.PARENT / 'predictions.jsonl.gz'), 'The fixed room parent changed')
    train = training(first)
    points, changed, dev = development(data, first, Fraction(str(freeze['margin'])))
    # The previous verifier checks the per-frame rational scores and aggregate
    # wins, ties and losses. Its comparison-family parent is this run's parent.
    checks = scores(first, report, points)
    old = read(replay.PARENT / 'verification.json')['development_repair_breakdown'][replay.policy.EDIT_MODE]
    targeted = {tuple(k) for k in old['room_slot_is_paid']}
    repairs, regressions = {}, {}
    for mode, vector in points.items():
        repairs[mode] = [key for key, values in vector.items() if values[0][0] > values[1][0]]
        regressions[mode] = [key for key, values in vector.items() if values[0][0] < values[1][0]]
        require(report['route_changes'][mode] == {'switched': len(changed[mode]), 'clean_repairs': len(repairs[mode]),
                                                 'clean_regressions': len(regressions[mode])}, 'Route summary disagrees')
    atomic_json(output, {'verifier': sha(__file__), 'artifacts': digests, 'training': train, 'development': dev,
                         'comparison_point_differences': checks, 'switched_certificates': {m: len(r) for m, r in changed.items()},
                         'previous_paid_room_cases_repaired': {m: len(targeted.intersection(keys)) for m, keys in repairs.items()},
                         'repair_keys': repairs, 'regression_keys': regressions})
    print(f'Verified {sum(len(r) for r in changed.values())} switch certificates and {checks} paired point differences.', flush=True)


def scores(first, report, points):
    methods = replay.CANDIDATE, *replay.CONTROLS
    blocks = {(m, c) for m in replay.MODES for c in audit.CHANNELS}
    checks = 0
    for block in previous.load(first / 'paired.jsonl.gz'):
        mode, channel = block['mode'], block['channel']
        blocks.remove((mode, channel))
        require(tuple(block['methods']) == methods, 'The compared methods changed')
        vector = {tuple(row['key']): [audit.expected(p, channel) for p in points[mode][tuple(row['key'])]]
                  for row in block['values']}
        require(vector.keys() == points[mode].keys(), 'A comparison score is missing')
        for row in block['values']:
            require(all(abs(float(a)-b) < 1e-12 for a, b in zip(vector[tuple(row['key'])], row['points'], strict=True)),
                    'A stored frame score differs from the exact rational value')
        hotels = [k for k in vector if k[1].startswith('Hotels_')]
        for group, keys in (('all', list(vector)), ('hotels', hotels)):
            published = report['comparisons'][group][mode][channel]
            require(published['denominator'] == len(keys)
                    and abs(float(100*sum(vector[k][0] for k in keys)/len(keys))-published['candidate_pct']) < 1e-9,
                    'The aggregate score differs')
            for i, method in enumerate(methods[1:], 1):
                delta = [vector[k][0] - vector[k][i] for k in keys]
                v = published['comparisons'][method]
                require(abs(float(100*sum(delta)/len(keys))-v['delta_pp']) < 1e-9
                        and [sum(x > 0 for x in delta), sum(x == 0 for x in delta), sum(x < 0 for x in delta)] == v['win_tie_loss']
                        and v['passed'] == (v['ci_pp'][0] > 0), 'The paired difference or verdict differs')
                checks += 1
    require(not blocks and report['family'] == read(replay.PARENT / 'development.json')['family'] + checks,
            'A paired block or family was changed')
    return checks


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'first', 'second', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.first, args.second, args.output)
