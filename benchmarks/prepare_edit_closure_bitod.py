"""Materialize the audited public BiToD one-read evaluation input and its separate reference."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from experiments.io import atomic_json, sha
from .results.edit_closure_factorial_20261126 import audit_bitod


ROOT = Path(__file__).resolve().parent/'results'
AUDIT = ROOT/'edit_closure_factorial_20261126/bitod-audit.json'
PROTOCOL = ROOT/'edit_closure_paper_matrix_20261125/PROTOCOL.md'


def verified_inputs(test, apis, audit):
    if (audit['source'] != sha(audit_bitod.__file__) or audit['release']['sha256'] != audit_bitod.TEST_SHA
            or sha(test) != audit_bitod.TEST_SHA or audit['model_scored']):
        raise ValueError('Expected the originally audited and unscored BiToD English test release')
    schema = {}
    for service, receipt in sorted(audit['api_files'].items()):
        path = apis/(service+'.json')
        if sha(path) != receipt['sha256']:
            raise ValueError(f'Unexpected API definition for {service}')
        schema[service] = {slot['Name']: sorted({str(v).casefold() for v in slot['Categories']})
                           for slot in audit_bitod.read(path)['input']
                           if slot['Type'] == 'Categorical' and slot.get('Categories')}
    return audit_bitod.read(test), schema


def categorical_call(event, fields):
    values = {}
    for argument in event['Constraints']:
        for slot, expression in argument.items():
            if slot not in fields:
                continue
            match = audit_bitod.PARAM.fullmatch(expression)
            if match is None:
                raise ValueError(f'Unexpected BiToD API argument syntax for {slot}')
            relation, value = match.groups()
            value = value.casefold()
            values[slot] = value if relation == 'equal_to' and value in fields[slot] else None
    return values


def materialize(data, schema, roster):
    by_case = {(r['dialogue'], r['event']): r for r in roster}
    if len(by_case) != len(roster):
        raise ValueError('Duplicate frame in the original BiToD roster')
    inputs, answers = [], []
    supported, mismatched = Counter(), Counter()
    for dialogue, raw in sorted(data.items()):
        prefix, latest = [], defaultdict(dict)
        for event_number, event in enumerate(raw['Events']):
            role = event['Agent']
            if role == 'Wizard' and 'API' in event:
                api = event['API']
                latest[api].update({slot: (event_number, value)
                                    for slot, value in categorical_call(event, schema[api]).items()})
            elif role in ('User', 'Wizard') and event.get('Text'):
                prefix.append({'event': event_number, 'speaker': role, 'text': event['Text']})
            case = by_case.pop((dialogue, event_number), None)
            if case is None:
                continue
            api = case['api']
            addresses = [[s, at] for s, (at, _) in sorted(latest[api].items())]
            if (role != 'User' or event['active_intent'] != api or len(addresses) < 2
                    or addresses != case['addresses'] or any(at >= event_number for _, at in addresses)):
                raise ValueError(f'BiToD event or causal address roster differs at {dialogue}/{event_number}')
            state = {s: None for s in schema[api]}
            for slot, value in event['state'][api].items():
                if slot in state:
                    if value['relation'] != 'equal_to' or len(value['value']) != 1:
                        raise ValueError(f'Expected a single native reference for {dialogue}/{event_number}/{slot}')
                    value = str(value['value'][0]).casefold()
                    if value not in schema[api][slot]:
                        raise ValueError(f'Native reference is outside the published alphabet at {dialogue}/{event_number}/{slot}')
                    state[slot] = value
            readings = []
            for slot, at in addresses:
                value = latest[api][slot][1]
                if value is None:
                    raise ValueError(f'A nominated address does not have a legal equality value: {dialogue}/{at}/{slot}')
                readings.append({'slot': slot, 'event': at, 'value': value})
                supported[api] += 1
                mismatched[api] += int(value != state[slot])
            identity = {'dialogue': dialogue, 'event': event_number, 'api': api}
            inputs.append({**identity, 'prefix': list(prefix), 'addresses': addresses})
            answers.append({**identity, 'state': state, 'readings': readings})
    if by_case:
        raise ValueError('The BiToD release is missing shortlisted frames')
    return inputs, answers, dict(supported), dict(mismatched)


def run(test, apis, output):
    audit = audit_bitod.read(AUDIT)
    data, schema = verified_inputs(test, apis, audit)
    inputs, answers, supported, mismatched = materialize(data, schema, audit['equality_subset'])
    if len(inputs) != 349 or len({r['dialogue'] for r in inputs}) != 193:
        raise ValueError('The originally audited BiToD shortlist changed')
    output.mkdir(parents=True)
    intake, gold = output/'public-inputs.json', output/'reference.json'
    atomic_json(intake, {'source': 'BiToD-English-test', 'read_budget': 1, 'categorical_schema': schema, 'frames': inputs})
    atomic_json(gold, {'public_input_sha256': sha(intake), 'frames': answers})
    atomic_json(output/'receipt.json', {'stage': 'public_cross_corpus_candidate', 'source': sha(__file__),
        'source_audit_sha256': sha(AUDIT), 'original_protocol_sha256': sha(PROTOCOL), 'public_input_sha256': sha(intake),
        'reference_sha256': sha(gold), 'read_budget': 1, 'iid_replacement_rate': 0.25,
        'frames': len(inputs), 'dialogues': len({r['dialogue'] for r in inputs}), 'frames_by_api': dict(Counter(r['api'] for r in inputs)),
        'legal_addresses_by_api': supported, 'historical_values_differing_from_current_state_by_api': mismatched,
        'previous_source_overlap_audit': audit['prior_overlap'], 'original_cohorts_locked': 0, 'model_scored': False})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('test', 'apis', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.test, args.apis, args.output)
