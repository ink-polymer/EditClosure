"""Recompute exact room replay scores independently from the raw call responses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from experiments.io import atomic_json, sha
from . import sgd_room_ownership_replay as replay


FILES = ('freeze.json', 'training.jsonl.gz', 'predictions.jsonl.gz', 'paired.jsonl.gz', 'development.json')
CHANNELS = {'clean': (Fraction(0), False), 'iid10': (Fraction(1, 10), False),
            'iid25': (Fraction(1, 4), False), 'iid40': (Fraction(2, 5), False),
            'burst25': (Fraction(1, 4), False), 'shift25': (Fraction(1, 4), True)}
previous = replay.party.previous
read = replay.GATE.intake.read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def training(first, freeze):
    original, receipt = previous.archive.load(previous.TRAIN_SOURCE, 'training')
    require(receipt == freeze['training_parent'], 'The training parent changed')
    addresses, frames = 0, 0
    for row in previous.load(first / 'training.jsonl.gz'):
        old = original.pop(tuple(row['key']))
        require(row['history'] == old['history'] and row['scores'][replay.BASE] == old['scores'][replay.BASE],
                'The old training response scores changed')
        require(set(row['choices'].values()) == {old['choices'][replay.BASE]}, 'A training arm changed its address')
        addresses += len(row['history'])
        frames += 1
    require(not original, 'Training coverage was incomplete')
    return frames, addresses


def branches(prediction, address, dimensions):
    require(prediction['reads'] == [address], 'A compared arm changed the paid address')
    paid, _ = address
    outputs = {}
    for branch in prediction['branches']:
        for y in branch['responses']:
            require(y not in outputs, 'A response appeared in multiple branches')
            outputs[y] = tuple(branch['state'])
    require(set(outputs) == set(range(2, dimensions[paid])), 'The response alphabet changed')
    return outputs


def development(data, first, report):
    roster, dialogues, _ = previous.native.menu(data)
    lookup = {(d.cluster, d.service): d for d in dialogues}
    parent = replay.PARENT / 'predictions.jsonl.gz'
    require(report['parent_predictions'] == sha(parent), 'The restaurant replay changed')
    frozen = {tuple(r['key']): {**r['original'], **r['updates'].get('partial_recap', {})}
              for r in previous.load(parent)}
    oracle = {tuple(r['key']): r for r in previous.load(replay.party.FRONTIER / 'addresses.jsonl.gz')}
    old_repairable = {key for key, row in oracle.items()
                      if any(slot == 'number_of_rooms' for _, slot, _ in row['single_slot_repairs']['linked_handoff'])}
    require(frozen.keys() == roster.keys() == oracle.keys(), 'The data rosters differ')
    methods = replay.CANDIDATE, *replay.CONTROLS
    points = {m: {} for m in replay.MODES}
    receipts = {m: Counter() for m in replay.MODES}
    residuals = {m: defaultdict(list) for m in replay.MODES}
    for row in previous.load(first / 'predictions.jsonl.gz'):
        key = tuple(row['key'])
        original = frozen.pop(key)
        require(original == row['original'], 'A frozen parent response table changed')
        require(row['updates'].keys() == row['claims'].keys(), 'An edit is missing its public claim')
        d = lookup[key[:2]]
        dimensions = tuple(map(len, d.domains))
        gold = d.turns[key[-1]].reference
        controls = {**original, replay.REFERENCE: original[replay.CANDIDATE]}
        for mode in replay.MODES:
            claim = row['claims'].get(mode)
            if claim:
                require(claim['stamp'] <= key[-1] and d.slots[claim['slot']] == 'number_of_rooms',
                        'A claim is outside the visible prefix or its designated slot')
                receipts[mode]['claims'] += 1
                receipts[mode]['matching_claims'] += int(claim['value'] == gold[claim['slot']])
            arms = {**controls, **row['updates'].get(mode, {})}
            scores = []
            for method in methods:
                address, = controls[method]['reads']
                require(address in roster[key]['addresses'], 'A read address is illegal')
                slot, stamp = address
                before = branches(controls[method], address, dimensions)
                after = branches(arms[method], address, dimensions)
                for y, old in before.items():
                    changed = [i for i, (a, b) in enumerate(zip(old, after[y], strict=True)) if a != b]
                    require(not changed or (claim and changed == [claim['slot']] and slot not in changed
                                             and after[y][claim['slot']] == claim['value']),
                            'A room revision changed other slots or touched the paid response')
                actual = d.domains[slot].index(d.turns[stamp].earlier_call[d.slots[slot]])
                hits = {y: int(state == gold) for y, state in after.items()}
                scores.append((hits[actual], sum(hits.values()), hits[2 + (actual-1) % len(hits)], len(hits)))
            points[mode][key] = scores
            revised, old = scores[0][0], scores[1][0]
            if revised > old:
                residuals[mode]['repaired'].append(key)
            elif revised < old:
                residuals[mode]['regressed'].append(key)
            elif key in old_repairable:
                paid, _ = controls[replay.CANDIDATE]['reads'][0]
                reason = ('missing_room_claim' if not claim or gold[claim['slot']] != claim['value'] else
                          'room_slot_is_paid' if claim['slot'] == paid else 'remaining_closed_update_gap')
                residuals[mode][reason].append(key)
    require(not frozen, 'Development coverage was incomplete')
    return points, receipts, residuals, len(old_repairable)


def expected(point, scenario):
    rate, shift = CHANNELS[scenario]
    clean, count, rotated, width = point
    return (1-rate)*clean + rate*(rotated if shift else Fraction(count, width))


def scores(first, report, points):
    methods = replay.CANDIDATE, *replay.CONTROLS
    pending = {(m, c) for m in replay.MODES for c in CHANNELS}
    checks = 0
    for block in previous.load(first / 'paired.jsonl.gz'):
        mode, channel = block['mode'], block['channel']
        pending.remove((mode, channel))
        require(tuple(block['methods']) == methods, 'The paired comparison methods changed')
        vector = {}
        for row in block['values']:
            key = tuple(row['key'])
            vector[key] = [expected(point, channel) for point in points[mode][key]]
            require(all(abs(float(a)-b) < 1e-12 for a, b in zip(vector[key], row['points'], strict=True)),
                    'A rational per-frame score differs from the published value')
        require(vector.keys() == points[mode].keys(), 'A paired score is missing')
        hotels = [key for key in vector if key[1].startswith('Hotels_')]
        for group, keys in (('all', list(vector)), ('hotels', hotels)):
            result = report['comparisons'][group][mode][channel]
            require(result['denominator'] == len(keys), 'A comparison denominator changed')
            new = [vector[key][0] for key in keys]
            require(abs(float(100*sum(new)/len(keys))-result['candidate_pct']) < 1e-9,
                    'The candidate aggregate score differs')
            for i, method in enumerate(methods[1:], 1):
                differences = [value-vector[key][i] for key, value in zip(keys, new, strict=True)]
                row = result['comparisons'][method]
                require(abs(float(100*sum(differences)/len(keys))-row['delta_pp']) < 1e-9,
                        'A paired point difference differs')
                require([sum(v > 0 for v in differences), sum(v == 0 for v in differences),
                         sum(v < 0 for v in differences)] == row['win_tie_loss'], 'A paired win/tie/loss count differs')
                require(row['passed'] == (row['ci_pp'][0] > 0), 'A threshold verdict differs')
                checks += 1
    require(not pending, 'A mode or channel was omitted')
    require(report['family'] == read(replay.PARENT / 'development.json')['family'] + checks,
            'The multiple-comparison family changed')
    return checks


def verify(data, first, second, output):
    digests = {name: sha(first / name) for name in FILES}
    require(digests == {name: sha(second / name) for name in FILES}, 'The two replay outputs differ')
    freeze, report = (read(first / name) for name in ('freeze.json', 'development.json'))
    for item in (freeze, report):
        require(item['source'] == sha(replay.__file__) and item['policy'] == sha(replay.policy.__file__)
                and item['read_budget'] == 1, 'The recorded implementation or read budget differs')
    require(freeze['trace'] == digests['training.jsonl.gz'] and report['freeze'] == digests['freeze.json']
            and report['predictions'] == digests['predictions.jsonl.gz']
            and report['paired_trace'] == digests['paired.jsonl.gz'], 'The frozen evidence chain changed')
    training_frames, training_addresses = training(first, freeze)
    points, claims, residuals, repairable = development(data, first, report)
    comparisons = scores(first, report, points)
    atomic_json(output, {'verifier': sha(__file__), 'artifacts': digests, 'training_frames': training_frames,
                        'training_addresses_verified': training_addresses, 'matched_point_differences_verified': comparisons,
                        'development_claims': claims, 'room_repairable_frames_in_parent': repairable,
                        'development_repair_breakdown': residuals})
    print(f'Verified {training_frames} training frames and {comparisons} paired point differences.', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'first', 'second', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.first, args.second, args.output)
