"""Run the training-locked composition on native prefixes without archived predictions."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

from experiments.io import atomic_json, sha
from . import sgd_screened_composition_replay as composition


def locked_candidate(path):
    protocol = composition.GATE.pinned_protocol(sgd_candidate=composition.UPDATES.OFFER_BINDING_MODE)
    prediction = protocol['sgd_prediction']
    runtime = prediction['quantity_revision']
    configuration, receipts = composition.selection(runtime)
    freeze = composition.GATE.intake.read(path)
    if (freeze['stage'] != 'candidate_training_freeze' or freeze['read_budget'] != 1
            or freeze['base_prediction'] != prediction or freeze['source'] != sha(composition.__file__)
            or freeze['policy'] != sha(composition.policy.__file__) or freeze['selected'] != asdict(configuration)
            or freeze['components'] != receipts or not freeze['training']['admitted']
            or freeze['training']['trace'] != sha(path.parent / 'training.jsonl.gz')):
        raise ValueError('The native candidate failed its joint training lock')
    return runtime, configuration


def predict(dialogues, addresses, models, runtime, configuration):
    """Start at raw prefixes, generating the original controls and the locked composition."""
    base = {tuple(row['key']): row['arms'] for row in composition.NATIVE.replay(dialogues, addresses, models, runtime)}
    if base.keys() != addresses.keys():
        raise ValueError('The native prediction path omitted a requested prefix')
    return list(composition.replan(dialogues, addresses, base, models, runtime, configuration))


def probe_addresses(roster, snapshot):
    # Native replay consumes all legal frames of each supplied service trajectory.
    families = [*composition.GROUPS[1:], 'Hotels']
    selected, groups = set(), {}
    for family in families:
        available = [k for k in sorted(roster) if composition.stage.family(k[1]) == family]
        by_dialogue = {}
        for key in available:
            by_dialogue.setdefault(key[:2], []).append(key)
        active = [keys for keys in by_dialogue.values() if any(snapshot[k]['proof'] for k in keys)]
        inactive = [keys for keys in by_dialogue.values() if not any(snapshot[k]['proof'] for k in keys)]
        chosen = [k for trajectory in (*active[:1], *inactive[:1]) for k in trajectory]
        if not chosen:
            raise ValueError(f'The original development archive did not cover {family}')
        groups[family] = len(chosen)
        selected.update(chosen)
    return {k: v['addresses'] for k, v in roster.items() if k in selected}, groups


def probe(data, source, output):
    freeze = source / 'freeze.json'
    runtime, configuration = locked_candidate(freeze)
    roster, dialogues, _ = composition.carrier.native.menu(data)
    prior = composition.GATE.intake.read(source / 'development.json')
    trace = source / 'predictions.jsonl.gz'
    if prior['predictions'] != sha(trace) or prior['freeze'] != sha(freeze):
        raise ValueError('The archived replay receipt differs from the locked candidate')
    snapshot = {tuple(r['key']): r for r in composition.carrier.load(trace)}
    # Select from public evidence, without consulting the outcome of a branch.
    addresses, view = probe_addresses(roster, snapshot)
    identities = {k[:2] for k in addresses}
    native = [d for d in dialogues if (d.cluster, d.service) in identities]
    result = predict(native, addresses, composition.NATIVE.load_models(data), runtime, configuration)
    totals = {'arms': 0, 'responses': 0}
    for row in result:
        archived = snapshot[tuple(row['key'])]
        expected = {k: v for k, v in archived['arms'].items() if k != composition.EXPLORATORY}
        proof = row['proof']
        if proof:
            proof = {**proof, 'terminal': {str(i): v for i, v in proof['terminal'].items()}}
        if expected != row['arms'] or proof != archived['proof']:
            raise ValueError('Native inference failed to reproduce the selection or branches')
        totals['arms'] += len(expected)
        totals['responses'] += sum(len(b['responses']) for arm in expected.values() for b in arm['branches'])
    if {tuple(row['key']) for row in result} != addresses.keys():
        raise ValueError('The native integration probe dropped a prefix')
    atomic_json(output, {'source': sha(__file__), 'training_freeze': sha(freeze), 'archived_predictions': sha(trace),
                         'stage': 'archived_development_native_integration', 'read_budget': 1,
                         'groups': view, 'frames': len(result), **totals})
    print(f'Raw native path reproduced {len(result)} frames and {totals["responses"]} response branches.', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'source', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    probe(args.data, args.source, args.output)
