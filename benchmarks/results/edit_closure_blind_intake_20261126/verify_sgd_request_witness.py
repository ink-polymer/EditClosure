"""Audit the request-witness acceptance path on already used SGD inputs."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_fresh_sgd_replay as native
from benchmarks.edit_closure_fresh_dialogue_scores import SgdFrame, sgd_frames
from benchmarks.results.edit_closure_sgd_witness_route_20261127 import replay as study
from experiments.io import atomic_json, sha


UPDATE, EXT = native.updates, native.updates.witness_update


def development(data, protocol):
    root = Path(study.__file__).parent/'final'
    locked, summary = (study.AUDIT.read(root/f'{name}.json') for name in ('freeze', 'summary'))
    ledger = root/'development.jsonl.gz'
    modes = protocol['sgd_prediction']['quantity_revision']
    if (sha(ledger), sha(root/'freeze.json')) != (summary['development'], modes['request_witness']['freezes']['route']):
        raise ValueError('The archived route-development records changed')
    expected = study.ORIG.indexed(study.SCOPE.parent.load(ledger))
    scope_root = study.former.prior.ROOT
    old_summary = study.AUDIT.read(scope_root/'summary.json')
    archived_scope = scope_root/'development.jsonl.gz'
    if sha(archived_scope) != old_summary['development_sha256']:
        raise ValueError('The earlier scope records changed')
    scoped = study.ORIG.indexed(study.SCOPE.parent.load(archived_scope))

    stream, fixed, split, _, _, _ = study.AUDIT.load_run(data)
    starting = {tuple(r['key']): r['original'] for r in native.read(native.INPUTS['joint'])['records']}
    old_methods = {UPDATE.PRIOR_FILL: study.SCOPE.parent.BASE,
                   UPDATE.PRIOR_QUANTITY: study.SCOPE.BASE, EXT.SCOPED_REFERENCE: modes['quantity_scope']['mode']}
    seen = set(split['seen_services'])
    points = defaultdict(list)
    tables = seed_checks = 0
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        row, earlier = expected.pop(key), scoped.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        history, peers, _ = native.witness.policies(visible, prefix, *fixed[:3], starting.pop(key), calibration=True)
        if history != row['history'] or history != earlier['history']:
            raise ValueError(f'The legal read menu changed at {key}')
        actual = UPDATE.response_states(visible, prefix, fixed, modes, peers)
        former = row['choices'][study.BASE]
        incumbent = earlier['anchors'][study.SCOPE.parent.ANCHOR]
        locators = {'candidate': row['choices'][locked['picked']], EXT.ROUTE_REFERENCE: former,
                    EXT.SCOPED_REFERENCE: former, UPDATE.FIXED_SCOPE: incumbent, UPDATE.PRIOR_FILL: incumbent,
                    UPDATE.PRIOR_QUANTITY: incumbent, **row['peers']}
        if locators.keys() != actual.keys():
            raise ValueError(f'The required response tables changed at {key}')
        label, receipts = study.AUDIT.RANK.factual(dialogue, prefix)
        dims = tuple(map(len, dialogue.domains))
        target = int(np.ravel_multi_index(label, dims))
        ground = SgdFrame(label, dialogue.domains, dict(zip(map(tuple, history), receipts, strict=True)))
        old_prefix = SimpleNamespace(cluster=prefix.cluster, service=prefix.service, anchors=prefix.anchors,
                                     fields=receipts)
        for name, (address, states) in actual.items():
            q = locators[name]
            if address != history[q]:
                raise ValueError(f'An original or matched address changed at {key}/{name}')
            state_ids = np.ravel_multi_index(states.T, dims)
            payoff = study.ORIG.score(state_ids, target, receipts[q]-2)
            if name in old_methods:
                if state_ids.tolist() != earlier['tables'][q][old_methods[name]]:
                    raise ValueError(f'An older response table changed at {key}/{name}')
            elif payoff != row['scores'][q]:
                raise ValueError(f'The revised decoder scores changed at {key}/{name}')
            payoff = np.asarray(payoff)
            packet = native.pack(address, states)
            hit = state_ids == target
            for scenario, (rate, kind) in gate.sgd_noise.SCENARIOS.items():
                found = gate.sgd_noise.arm_score(ground, key, packet, name, rate, kind)
                seeds = [int(hit[gate.sgd_noise.original.reading(old_prefix, q, len(hit)+2, rate, kind, seed)-2])
                         for seed in gate.sgd_noise.original.SEEDS]
                if found['seeds'] != seeds or abs(found['expected']-study.ORIG.expect(payoff, scenario)) > study.SCOPE.EPS:
                    raise ValueError(f'The seeded scoring path changed at {key}/{name}/{scenario}')
                seed_checks += len(seeds)
                if name == 'candidate' and scenario == 'iid25':
                    points['all'].append(found['expected'])
                    points['seen' if dialogue.service in seen else 'unseen'].append(found['expected'])
            tables += 1
    if expected or scoped or starting or len(points['all']) != 758:
        raise ValueError('The native development frame set changed')
    return {'frames': len(points['all']), 'one_read_tables': tables, 'seeded_checks': seed_checks,
            'iid25_accuracy_pct': {name: float(100*np.mean(values)) for name, values in points.items()}}


def production_packets(data, protocol):
    """Exercise the same prediction and paired-score entry points without a fresh lock."""
    archive = native.read(native.INPUTS['request_freeze'].with_name('historical.json'))
    result = {}
    specs, groups, references = {}, {}, {}
    for group, part in native.LEGACY.COHORTS.items():
        old = archive['records'][group]
        examples = sorted({r['key'][0] for r in old})[:2]
        chosen = defaultdict(dict)
        for row in old:
            chat, service, turn = row['key']
            if chat in examples:
                chosen[chat][service, turn] = row['history']
        roster = [{'native_id': chat, 'origin': ['sgd', chat], 'frames': [
            {'service': service, 'turn': turn, 'addresses': menu} for (service, turn), menu in chosen[chat].items()]}
                  for chat in examples]
        groups[group] = {'roster': roster}
        specs[group] = {'input': str((data/part).resolve())}
        dialogues = [d for d in native.SCREEN.read_split(data/part, multi=True)[0] if d.cluster in examples]
        references[group] = sgd_frames(dialogues, chosen)
    with TemporaryDirectory(prefix='editclosure-native-request-witness-') as directory:
        path = Path(directory)/'archived-sources.json'
        atomic_json(path, specs)
        predicted = native.predict_release(SimpleNamespace(sgd=data, input=path),
                                           {**protocol, 'intake': {'groups': groups}})
    packet = {'stage': native.STAGE, 'groups': predicted}
    noise = gate.noise_replay(packet, set(groups), protocol['sgd_candidate'])
    for group, rows in predicted.items():
        _, scores = gate.pair_rows(group, groups[group]['roster'], rows, protocol['rules'][group], references[group], ())
        result[group] = {'frames': len(rows), 'arms': scores.shape[1],
                         'fixed_noise_arms': len(noise['fixed_decoder'][group][0]['arms'])}
    return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('sgd', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    protocol = gate.pinned_protocol(sgd_candidate=EXT.MODE)
    verified = development(args.sgd, protocol)
    print('Archived development tables verified', verified, flush=True)
    production = production_packets(args.sgd, protocol)
    atomic_json(args.output, {'stage': 'archived_engine_regression', 'source': sha(__file__),
                              'identity': protocol['sgd_prediction'], 'scorer': protocol['source'],
                              'development': verified, 'production_packets': production})
