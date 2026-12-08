"""Decompose SGD development misses at the frozen single-read address."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_realized_read as frozen


rank, robust = frozen.rank, frozen.old
POLICY = 'nominal_signed_veto'
CATEGORIES = ('correct', 'wrong_ranking', 'needs_more_values', 'needs_more_edits', 'needs_both', 'outside_closed_support')


def miss_kind(event, target):
    if any(p[y] <= 0. for p, y in zip(event.beliefs, target, strict=True)):
        return 5
    width = np.count_nonzero(event.states[0] != target)
    inside_values = all(y in np.argsort(-p, kind='stable')[:3] for p, y in zip(event.beliefs, target, strict=True))
    if width <= 2 and inside_values:
        raise ValueError('The two-edit, two-alternative menu is incomplete')
    return 2 if width <= 2 else 3 if inside_values else 4


def audit(dialogue, prefix, previous, coefficient, local, pooled):
    address = [[i, t] for i, (t, *_) in prefix.anchors]
    if address != previous['history'] or any(t > prefix.turn for _, t in address):
        raise ValueError('Changed the legal read addresses')
    chosen = previous['selected'][POLICY]
    target, observed = rank.factual(dialogue, prefix)
    factors, _ = robust.schema_backoff(dialogue, local, pooled)
    mass = np.zeros((len(address), len(CATEGORIES)))
    clean = [None] * len(address)
    for event in rank.events(dialogue, prefix):
        q = event.field
        logp, x = rank.state_features(dialogue, event, factors)
        selected = (logp + x @ coefficient).argmax()
        correct = np.all(event.states == target, axis=1)
        kind = 0 if correct[selected] else 1 if correct.any() else miss_kind(event, target)
        exact = event.observed == observed[q]
        weight = frozen.RATE / (len(prefix.anchors[q][1][1]) - 2) + (1. - frozen.RATE) * exact
        mass[q, kind] += weight
        if exact:
            if clean[q] is not None:
                raise ValueError('A field has more than one clean response')
            clean[q] = kind
    np.testing.assert_allclose(mass.sum(axis=1), 1., atol=1e-12, rtol=0.)
    np.testing.assert_allclose(mass[:, 0], previous['expected'], atol=1e-12, rtol=0.)
    if any(c is None for c in clean) or [int(c == 0) for c in clean] != previous['clean']:
        raise ValueError('The previous clean results changed')
    return {'key': previous['key'], 'history': address, 'chosen': chosen, 'mass_by_address': mass.tolist(), 'clean': clean}


def summarize(rows):
    values = np.asarray([r['mass_by_address'][r['chosen']] for r in rows])
    rated = values.sum(axis=0)
    best = np.asarray([max(v[0] for v in r['mass_by_address']) for r in rows])
    correct_in_menu = np.asarray([max(v[0] + v[1] for v in r['mass_by_address']) for r in rows])
    output = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}),
              'selected_read_mass': dict(zip(CATEGORIES, rated.tolist(), strict=True)),
              'selected_read_percent': dict(zip(CATEGORIES, (100. * rated / len(rows)).tolist(), strict=True)),
              'best_address_fixed_decoder_percent': 100. * float(best.mean()),
              'best_address_best_menu_state_percent': 100. * float(correct_in_menu.mean()),
              'all_addresses_zero': int(np.count_nonzero(best == 0.))}
    return output


def run(paths):
    earlier, service, calibration, lock = map(rank.load, (paths.realized, paths.robust, paths.calibration, paths.reader_freeze))
    digests = {key: sha(getattr(paths, key)) for key in ('realized', 'robust', 'calibration', 'reader', 'reader_freeze')}
    if (earlier['stage'] != 'development' or earlier['source'] != sha(frozen.__file__) or earlier['rate'] != frozen.RATE
            or any(earlier['inputs'][k] != digests[k] for k in ('robust', 'calibration', 'reader', 'reader_freeze'))
            or service['source'] != sha(robust.__file__) or lock['model'] != digests['reader']):
        raise ValueError('Expected the pinned reader and the two prior SGD experiments')
    model = joblib.load(paths.reader)
    train, dev = [rank.read_split(paths.data/s) for s in ('train', 'dev')]
    left, right = ({rank.noisy.fingerprint(d) for d in data[0]} for data in (train, dev))
    if [train[2], dev[2]] != lock['datasets'][:2] or left & right or left | right != set(model['fit_text']):
        raise ValueError('Training and development no longer match the frozen datasets')

    def frames(part):
        for d, edits in rank.plans(part[0], model['hasher'], model['reader']):
            decoder = rank.retention.decoder(d, edits, calibration)
            for prefix in rank.slot.snapshots(d, decoder, calibration['floor'], history=True):
                yield d, prefix

    fitting = list(frames(train))
    if len(fitting) != lock['frames'][0]:
        raise ValueError('The original training roster changed')
    local, pooled = rank.train_relations(fitting), robust.schema_counts(fitting)
    coefficient = np.asarray(service['fit']['robust']['weights'])
    pending = {tuple(r['key']): r for r in earlier['records']}
    groups = {'seen': [], 'unseen': []}
    for d, p in frames(dev):
        original = pending.pop((p.cluster, p.service, p.turn))
        group = 'seen' if d.service in earlier['reader_training_services'] else 'unseen'
        groups[group].append(audit(d, p, original, coefficient, local, pooled))
    if pending or {s: len(rs) for s, rs in groups.items()} != {'seen': 413, 'unseen': 345}:
        raise ValueError('The development roster no longer matches')
    results = {g: summarize(rows) for g, rows in groups.items()}
    for group, r in results.items():
        print(group, r, flush=True)
    atomic_json(paths.output, {'stage': 'development_diagnostic', 'source': sha(__file__), 'inputs': digests,
                 'policy': POLICY, 'rate': frozen.RATE, 'categories': CATEGORIES, 'results': results, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'realized', 'robust', 'calibration', 'reader', 'reader-freeze', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
