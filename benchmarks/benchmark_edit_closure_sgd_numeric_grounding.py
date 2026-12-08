"""Compare schema-scoped numeric evidence on the fixed SGD read and state menu."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_terminal_evidence as prior
from . import edit_closure_sgd_numeric_grounding as grounding


rank, robust = prior.rank, prior.robust
MODES = ('frozen', 'previous', 'user_guard', 'two_sided_guard', 'grounded', 'grounded_guarded')


def text_tables(dialogue, turn):
    legacy = prior.evidence.public_evidence(dialogue, turn)
    numeric = grounding.numeric_evidence(dialogue, turn)
    scoped = tuple(a if b is None else b for a, b in zip(legacy, numeric, strict=True))
    return legacy, scoped, numeric


def training_rows(fitting, local):
    by_service = defaultdict(list)
    for d, p in fitting:
        by_service[d.service].append((d, p))
    features, scoped, bases, sizes, labels, masses, groups = [], [], [], [], [], [], []
    receipts = {}
    for index, (service, frames) in enumerate(sorted(by_service.items())):
        weights, offered = [], 0
        for d, p in frames:
            target, observations = rank.factual(d, p)
            legacy, typed, _ = text_tables(d, p.turn)
            for event in rank.events(d, p):
                offered += 1
                matches, = np.nonzero(np.all(event.states == target, axis=1))
                if not len(matches) or len(event.states) == 1:
                    continue
                logp, x = prior.design(d, p, event, local, legacy)
                raw = x[:, :len(prior.OLD)]
                features.append(x)
                scoped.append(np.column_stack((raw, prior.evidence.state_features(p, event, typed))))
                bases.append(logp)
                sizes.append(len(x))
                labels.append(int(matches[0]))
                q = event.field
                probability = rank.RATE / (len(p.anchors[q][1][1]) - 2) + (1. - rank.RATE) * (event.observed == observations[q])
                weights.append(probability / len(observations))
        masses.extend(np.asarray(weights) / sum(weights))
        groups.extend([index] * len(weights))
        receipts[service] = {'frames': len(frames), 'menus': len(weights), 'possible': offered}
    start = np.r_[0, np.cumsum(sizes[:-1])]
    common = (np.concatenate(bases), start, np.repeat(np.arange(len(start)), sizes), start + labels,
              np.asarray(masses), np.asarray(groups))
    return (np.concatenate(features), *common), (np.concatenate(scoped), *common), receipts


def decisions(dialogue, prefix, events, tables, models, factors, seen):
    legacy_text, scoped_text, numeric = tables
    frozen, old_text, fitted_text, old_tree, fitted_tree = models
    designs = [prior.design(dialogue, prefix, event, factors, legacy_text) for event in events]
    lengths = [len(logp) for logp, _ in designs]
    start = np.r_[0, np.cumsum(lengths[:-1])]
    segment = np.repeat(np.arange(len(start)), lengths)
    logp = np.concatenate([v for v, _ in designs])
    x = np.concatenate([v for _, v in designs])
    typed = np.column_stack((x[:, :len(prior.OLD)], np.concatenate([
        prior.evidence.state_features(prefix, event, scoped_text) for event in events
    ])))
    if seen:
        previously, grounded = logp + x @ old_text, logp + typed @ fitted_text
    else:
        previously = old_tree.decision_function(prior.tree_inputs(x, logp, start, segment, frozen))
        grounded = fitted_tree.decision_function(prior.tree_inputs(typed, logp, start, segment, frozen))
    scores = np.column_stack((logp + x @ frozen, previously, grounded))
    for event, rows in zip(events, np.split(scores, start[1:]), strict=True):
        fixed, old, typed = rows.argmax(axis=0)
        reject = grounding.protects(event.states, fixed, old, numeric)
        both = grounding.protects(event.states, fixed, old, numeric, require_system=True)
        reject_typed = grounding.protects(event.states, fixed, typed, numeric)
        yield (fixed, old, fixed if reject else old, fixed if both else old, typed, fixed if reject_typed else typed)


def evaluate(dialogue, prefix, archived, models, local, pooled, seen):
    addresses = [[i, t] for i, (t, *_) in prefix.anchors]
    if addresses != archived['history'] or any(t > prefix.turn for _, t in addresses):
        raise ValueError('The original one-read address set changed')
    field = archived['chosen']
    events = [e for e in rank.events(dialogue, prefix) if e.field == field]
    evidence = text_tables(dialogue, prefix.turn)
    factors, _ = robust.schema_backoff(dialogue, local, pooled)
    selected = list(decisions(dialogue, prefix, events, evidence, models, factors, seen))
    target, observations = rank.factual(dialogue, prefix)
    factual = observations[field]
    sums, gains, losses = (np.zeros(len(MODES)) for _ in range(3))
    clean, mass, trace = None, 0., []
    for event, indices in zip(events, selected, strict=True):
        states = event.states[np.asarray(indices)]
        scores = np.all(states == target, axis=1)
        exact = event.observed == factual
        weight = rank.RATE / len(events) + (1. - rank.RATE) * exact
        sums += weight * scores
        gains += weight * (scores > scores[0])
        losses += weight * (scores < scores[0])
        mass += weight
        if exact:
            clean = scores.astype(int).tolist()
        if len(set(indices)) != 1:
            affected = np.flatnonzero(np.any(states != states[0], axis=0))
            trace.append({'response': dialogue.domains[event.paid_slot][event.observed], 'weight': weight,
                          'clean': bool(exact), 'hits': scores.astype(int).tolist(), 'options': list(map(int, indices)),
                          'slots': {dialogue.slots[i]: {'predictions': [dialogue.domains[i][s[i]] for s in states],
                                                      'reference': dialogue.domains[i][target[i]],
                                                      'typed_user_values': [] if evidence[2][i] is None else [
                                                          v for k, v in enumerate(dialogue.domains[i]) if evidence[2][i][k, 0] > 0.
                                                      ]} for i in affected}})
    check = (0, prior.MODES.index('service_routed'))
    np.testing.assert_allclose(sums[:2], [archived['scores'][field][k] for k in check], atol=1e-12, rtol=0.)
    if clean is None or clean[:2] != [archived['clean'][field][k] for k in check] or abs(mass - 1.) > 1e-12:
        raise ValueError('Reconstruction changed the original observation or clean results')
    return {'key': archived['key'], 'history': addresses, 'chosen': field, 'scores': sums.tolist(), 'clean': clean,
            'gains': gains.tolist(), 'losses': losses.tolist(), 'controls': archived['controls'], 'changes': trace}


def run(paths):
    frozen, calibration, lock = map(rank.load, (paths.previous, paths.calibration, paths.reader_freeze))
    identity = {name: sha(getattr(paths, name)) for name in ('previous', 'reader', 'reader_freeze', 'calibration')}
    if (frozen['stage'] != 'development' or frozen['source'] != sha(prior.__file__)
            or frozen['implementation'] != sha(prior.evidence.__file__) or frozen['rate'] != rank.RATE
            or lock['model'] != identity['reader'] or any(frozen['inputs'][k] != identity[k] for k in frozen['inputs'] & identity.keys())):
        raise ValueError('Expected the exact prior evidence experiment')
    reader = joblib.load(paths.reader)
    raw = [rank.read_split(paths.data / s) for s in ('train', 'dev')]
    a, b = ({rank.noisy.fingerprint(d) for d in part[0]} for part in raw)
    if a & b or a | b != set(reader['fit_text']) or [v[2] for v in raw] != lock['datasets'][:2]:
        raise ValueError('Training and development sources changed')

    def frames(part):
        for d, edits in rank.plans(part[0], reader['hasher'], reader['reader']):
            decoder = rank.retention.decoder(d, edits, calibration)
            for p in rank.slot.snapshots(d, decoder, calibration['floor'], history=True):
                yield d, p

    training = list(frames(raw[0]))
    local, pooled = rank.train_relations(training), robust.schema_counts(training)
    legacy, typed, receipts = training_rows(training, local)
    if receipts != frozen['training']:
        raise ValueError('The original supervision menus changed')
    orig = np.asarray(frozen['fits']['frozen']['weights'])
    old_text = np.asarray(frozen['fits']['text_evidence']['weights'])
    refitted, fit = prior.fit(typed, (*range(len(prior.OLD)), *prior.TEXT))
    print('Training frames and response menus', len(training), sum(r['menus'] for r in receipts.values()), 'fit', fit['objective'], flush=True)
    old_tree = prior.fit_tree(legacy, orig)
    del legacy
    fitted = prior.fit_tree(typed, orig)
    del typed
    known = set(frozen['reader_training_services'])
    models = orig, old_text, refitted, old_tree, fitted
    by_key = {tuple(r['key']): r for r in frozen['records']}
    rows = [evaluate(d, p, by_key.pop((p.cluster, p.service, p.turn)), models, local, pooled, d.service in known)
            for d, p in frames(raw[1])]
    if by_key or len(rows) != lock['frames'][1]:
        raise ValueError('The original development decision roster changed')
    for arm, selection in (('all', rows), ('seen', [r for r in rows if r['key'][1] in known]),
                           ('unseen', [r for r in rows if r['key'][1] not in known])):
        print(arm, dict(zip(MODES, (100. * np.asarray([r['scores'] for r in selection]).mean(axis=0)).tolist(), strict=True)), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(grounding.__file__),
                 'inputs': identity, 'modes': MODES, 'reader_training_services': sorted(known), 'training': receipts,
                 'fit': fit, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for field in ('data', 'previous', 'reader', 'reader-freeze', 'calibration', 'output'):
        cli.add_argument('--' + field, type=Path, required=True)
    run(cli.parse_args())
