"""Replay the combined native SGD mode against both frozen component experiments."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_sgd_replay as native
from benchmarks import edit_closure_sgd_restaurant_property as combined
from benchmarks.edit_closure_fresh_dialogue_scores import SgdFrame
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_property_amenity_replay as amenity
from . import sgd_restaurant_price_override as price
from .sgd_missing_state_witnesses import legal_tables
from .verify_sgd_request_witness import production_packets


study, gate, BASE = price.study, price.gate, price.BASE
CONTROLS = (*combined.CONTROLS, *native.updates.PEERS)


def component_records(folder, trace, lock_digest, *, training, field):
    lock_path, path = folder/'freeze.json', folder/trace
    lock = study.AUDIT.read(lock_path)
    if sha(lock_path) != lock_digest:
        raise ValueError('Component training selection changed')
    if training:
        expected = lock[field]
    else:
        summary = study.AUDIT.read(folder/'summary.json')
        if summary['freeze'] != lock_digest:
            raise ValueError('Component development manifest changed')
        expected = summary['trace']
    if sha(path) != expected:
        raise ValueError('Component replay records changed')
    return study.ORIG.indexed(study.SCOPE.parent.load(path))


def streams(data, training):
    release, _, digest = study.AUDIT.RANK.read_split(data/('train' if training else 'dev'))
    reader_dir = study.AUDIT.RESULTS
    if digest != study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])['datasets'][0 if training else 1]:
        raise ValueError('The original SGD release changed')
    reader = joblib.load(reader_dir/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    if training:
        release = [d for d in release if d.service.startswith(('Homes_', 'Restaurants_'))]
    return study.AUDIT.CAL.shared.previous.frame_rows(release, reader, calibration)


def archived_menu(row, comparison, mode, q):
    for key in ('history', 'chosen', 'peers'):
        if row[key] != comparison[key]:
            raise ValueError(f'A component changed the original address menu for {row["key"]}')
    if row['scores'][BASE] != comparison['scores'][BASE]:
        raise ValueError(f'A component changed the original payoffs for {row["key"]}')
    return comparison['scores'][mode], q


def verify(data, fixed, runtime, training):
    local = runtime[combined.MODE]
    folder = study.ROOT.parent
    price_root, amenity_root = folder/'sgd-restaurant-price-override', folder/'sgd-property-amenity'
    price_rows = component_records(price_root, 'restaurant-training.jsonl.gz' if training else 'development.jsonl.gz',
                                   local['restaurant'], training=training, field='training_trace')
    amenity_rows = component_records(amenity_root, 'training.jsonl.gz' if training else 'development.jsonl.gz',
                                     local['property'], training=training, field='trace')
    if training:
        if not price_rows.keys().isdisjoint(amenity_rows) or len(price_rows) != 263 or len(amenity_rows) != 896:
            raise ValueError('Parent policies must have disjoint, complete training scopes')
        reference = price_rows | amenity_rows
        original_choices = {}
    else:
        old = study.ROOT/'development.jsonl.gz'
        lock = study.AUDIT.read(study.ROOT/'summary.json')
        if sha(old) != lock['development'] or lock['freeze'] != runtime[native.updates.BOOKING_QUANTITY_MODE]['freeze']:
            raise ValueError('The original development archive changed')
        reference = study.ORIG.indexed(study.SCOPE.parent.load(old))
        if price_rows.keys() != reference.keys() or amenity_rows.keys() != reference.keys():
            raise ValueError('The component development rosters differ')
        original_choices = {tuple(r['key']): r['original'] for r in native.read(native.INPUTS['joint'])['records']}
        for row in reference.values():
            row['scores'][BASE] = row['scores'][runtime[native.updates.BOOKING_QUANTITY_MODE]['selected']]
    _, _, (_, original, composed) = study.SCOPE.read_input('training' if training else 'development')
    base_runtime = {k: v for k, v in runtime.items() if k != combined.MODE}
    report, audit = [], Counter()
    seeds = {condition: Counter() for condition in gate.sgd_noise.SCENARIOS}
    for dialogue, prefix in streams(data, training):
        key = prefix.cluster, prefix.service, prefix.turn
        row = reference.pop(key)
        history, incumbent = row['history'], row['chosen']
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        if training:
            # Production acquisition on train is already frozen; assign the same legal
            # index to each peer to exercise the native emission path on that branch.
            peers = dict.fromkeys(native.updates.PEER_READS, incumbent)
        else:
            menu, peers, _ = native.witness.policies(visible, prefix, *fixed[:3], original_choices.pop(key), calibration=True)
            if menu != history or any(history[peers[k]] != history[row['peers'][m]]
                                      for m, k in zip(native.updates.PEERS, native.updates.PEER_READS, strict=True)):
                raise ValueError(f'An original comparison address changed: {key}')
        actual = native.updates.response_states(visible, prefix, fixed, runtime, peers)
        before = native.updates.response_states(visible, prefix, fixed, base_runtime, peers)
        if actual.keys() != before.keys() | set(combined.CONTROLS):
            raise ValueError(f'The original control frame set changed: {key}')
        dims = tuple(map(len, dialogue.domains))
        grid = state_grid(dims)
        initial = [np.asarray(original[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR]) for q in range(len(history))]
        tables = [np.ravel_multi_index(t.T, dims) for _, t in legal_tables(visible, prefix, fixed, base_runtime, history)]
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        if dialogue.service.startswith('Restaurants_'):
            archived = price_rows[key]
            expected, q = archived_menu(row, archived, combined.PRICE_SELECTION, archived['price_address'])
            claims = price.policy.proposals(visible, prefix.turn, prefix.posterior)
            panels, selected = price.panels_for_price(dialogue.domains, claims, grid, history, initial, tables, protected,
                                                      incumbent, local['margin'])
            augmented = panels[combined.PRICE_SELECTION]
        elif dialogue.service.startswith('Homes_'):
            archived = amenity_rows[key]
            expected, q = archived_menu(row, archived, combined.PROPERTY_SELECTION,
                                        archived['addresses'][combined.PROPERTY_SELECTION])
            facts = amenity.policy.evidence(visible, prefix.turn)
            augmented, selected = amenity.policy.responses(dialogue.domains, grid, history, initial, tables, protected,
                incumbent, facts, prefix.turn, local['margin'])[combined.PROPERTY_SELECTION]
        else:
            expected, q = row['scores'][BASE], incumbent
            augmented, selected = tables, incumbent
        if selected != q:
            raise ValueError(f'The archived policy selected a different address: {key}')
        counterpart, address = combined.apply(dialogue, prefix.turn, prefix.posterior, grid, history, initial, tables,
                                             protected, incumbent, local['margin'])
        if address != q or any(not np.array_equal(a, b) for a, b in zip(counterpart, augmented, strict=True)):
            raise ValueError(f'Native policy or component changed under masking: {key}')
        locators = {'candidate': (q, augmented[q]), combined.BOOKING_REFERENCE: (incumbent, tables[incumbent]),
                    combined.FIXED_READ: (incumbent, augmented[incumbent]),
                    **{m: (row['peers'].get(m, incumbent), augmented[row['peers'].get(m, incumbent)])
                       for m in native.updates.PEERS}}
        for method, (expected_q, table) in locators.items():
            found_q, found = actual[method]
            if found_q != history[expected_q] or not np.array_equal(found, grid[table]):
                raise ValueError(f'Native one-read output differs from the archived component: {key}/{method}')
            audit['one_read_vectors'] += len(table)
        for method in before.keys() - {'candidate', *native.updates.PEERS, native.updates.FIXED_SCOPE,
                                       native.updates.witness_update.ROUTE_REFERENCE}:
            if before[method][0] != actual[method][0] or not np.array_equal(before[method][1], actual[method][1]):
                raise ValueError(f'An earlier decoder control changed: {key}/{method}')
        truth, observed = study.AUDIT.RANK.factual(dialogue, prefix)
        exact = np.ravel_multi_index(truth, dims)
        old_scores = [study.ORIG.score(t, exact, y-2) for t, y in zip(tables, observed, strict=True)]
        new_scores = [study.ORIG.score(t, exact, y-2) for t, y in zip(augmented, observed, strict=True)]
        if old_scores != row['scores'][BASE] or new_scores != expected:
            raise ValueError(f'The independent component score tables changed: {key}')
        scores = {'candidate': new_scores[q], combined.BOOKING_REFERENCE: old_scores[incumbent],
                  combined.FIXED_READ: new_scores[incumbent],
                  **{m: new_scores[row['peers'].get(m, incumbent)] for m in native.updates.PEERS}}
        ground = SgdFrame(truth, dialogue.domains, dict(zip(map(tuple, history), observed, strict=True)))
        for scenario, (rate, kind) in gate.sgd_noise.SCENARIOS.items():
            actual_scores = {}
            for method in locators:
                payoff = gate.sgd_noise.arm_score(ground, key, native.pack(*actual[method]), method, rate, kind)
                if abs(payoff['expected']-study.ORIG.expect(np.asarray(scores[method]), scenario)) > study.SCOPE.EPS:
                    raise ValueError(f'The native noise score changed: {key}/{scenario}/{method}')
                actual_scores[method] = payoff
            if q != incumbent or not np.array_equal(augmented[q], tables[incumbent]):
                before_seeds = actual_scores[combined.BOOKING_REFERENCE]['seeds']
                after_seeds = actual_scores['candidate']['seeds']
                seeds[scenario].update('repair' if n > b else 'regression' if n < b else 'tie'
                                       for b, n in zip(before_seeds, after_seeds, strict=True))
        audit['frames'] += 1
        audit['changed_addresses'] += int(q != incumbent)
        report.append({'key': key, 'endpoints': 0, 'history': history, 'old_address': incumbent, 'address': q,
                       'expectations': scores})
    if reference or original_choices or audit['frames'] != (1159 if training else 758):
        raise ValueError('Native replay missed an original frame')
    return report, {**audit, 'seeded_changes_on_modified_frames': seeds}


def values(rows, mode, noise):
    return study.ORIG.expect(np.asarray([r['expectations'][mode] for r in rows]), noise)


def run(data, output):
    protocol = gate.pinned_protocol(sgd_candidate=combined.MODE)
    runtime = protocol['sgd_prediction']['quantity_revision']
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    train, train_audit = verify(data, fixed, runtime, True)
    development, dev_audit = verify(data, fixed, runtime, False)
    print('native frames', train_audit['frames'], dev_audit['frames'], flush=True)
    seen = set(cuts['seen_services'])
    groups = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
              'unseen': [r for r in development if r['key'][1] not in seen],
              'restaurants': [r for r in development if r['key'][1].startswith('Restaurants_')],
              'homes': [r for r in development if r['key'][1].startswith('Homes_')]}
    earlier = study.AUDIT.read(study.ROOT.with_name('sgd-property-amenity')/'summary.json')
    family = earlier['family']+len(groups)*len(study.SCOPE.SCENARIOS)*len(CONTROLS)
    rule = {'metrics': ['state'], 'controls': CONTROLS}
    reports = {g: {n: gate.comparisons(rows, np.column_stack([values(rows, m, n) for m in ('candidate', *CONTROLS)])
                                      [:, :, None], rule, family)['state'] for n in study.SCOPE.SCENARIOS}
               for g, rows in groups.items()}
    training = {}
    for n in study.SCOPE.SCENARIOS:
        difference = values(train, 'candidate', n)-values(train, combined.BOOKING_REFERENCE, n)
        training[n] = {'all_training_gain_pp': 100.*float(difference.sum())/5629,
                       'improved_frames': int((difference > 1e-12).sum()),
                       'regressed_frames': int((difference < -1e-12).sum())}
    output.mkdir()
    receipts = output/'development.jsonl.gz'
    study.ORIG.dump(receipts, development)
    atomic_json(output/'summary.json', {'stage': 'restaurant_property_native_archive', 'source': sha(__file__),
                'runtime': protocol['sgd_prediction'], 'gate_source': protocol['source'], 'family': family,
                'development_trace': sha(receipts), 'training_scope_verification': train_audit,
                'development_verification': dev_audit, 'training_overall_effects': training, 'views': reports})
    print('training', training, flush=True)
    packets = production_packets(data, protocol)
    atomic_json(output/'production.json', {'stage': 'restaurant_property_archived_packet_regression',
                                           'runtime': protocol['sgd_prediction'], 'groups': packets})
    print('archived production packets', packets, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('sgd', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    opts = cli.parse_args()
    run(opts.sgd, opts.output)
