"""Calibrate pre-read SGD slot beliefs and reuse the closed single-read likelihood."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_sgd_information import information
from . import benchmark_edit_closure_sgd_shared_posterior as shared
from .edit_closure_dialogue import TOKEN, mentions
from .edit_closure_sgd_evidence import negatively_mentioned


branch, rank, trial = shared.branch, shared.rank, shared.trial
INPUTS = ('shared', 'numeric', 'backbone', 'reader', 'reader_freeze', 'calibration')
MODES = {'address': 0, 'rerank': 1, 'targeted': 2, 'joint': 1, 'targeted_joint': 2}
MATCHED = {'matched_ec2': 1, 'matched_mi': 1, 'independent': 3}
ACCOUNT_NAMES = ('account_type', 'recipient_account_type')
DETERMINERS = frozenset(('my', 'your', 'their', 'our', 'his', 'her', 'its', 'the', 'a', 'an', 'own'))


def accounts(dialogue, turn):
    """Assign an explicitly directional account mention to just one slot."""
    slots = {name: i for i, name in enumerate(dialogue.slots) if name in ACCOUNT_NAMES}
    if set(slots) != set(ACCOUNT_NAMES):
        return {}
    current = {}
    for time, step in enumerate(dialogue.turns[:turn + 1]):
        for side, line in enumerate((step.user, step.system)):
            words = tuple(TOKEN.findall(line.casefold()))
            authored = {name: set() for name in slots}
            unbound = set()
            for value in set().union(*(dialogue.domains[i][2:] for i in slots.values())):
                for pos in mentions(words, value):
                    start = pos
                    while start and pos - start < 3 and words[start - 1] in DETERMINERS:
                        start -= 1
                    prefix = words[start - 1] if start else ''
                    if negatively_mentioned(words, start) or negatively_mentioned(words, start - 1):
                        continue
                    if prefix in ('to', 'into'):
                        authored['recipient_account_type'].add(value)
                    elif prefix in ('from', 'in'):
                        authored['account_type'].add(value)
                    else:
                        unbound.add(value)
            direct = {name for name, values in authored.items() if values}
            if not direct:
                authored['account_type'] = unbound
            for name, values in authored.items():
                if values:
                    current[slots[name], side] = (values, 1. / (1. + turn - time), name in direct)
    return {i: tuple(current.get((i, side)) for side in (0, 1)) for i in slots.values()}


def features(dialogue, prefix):
    _, typed, numeric = trial.text_tables(dialogue, prefix.turn)
    scoped = branch.compounds.evidence(dialogue, prefix.turn, numeric)
    roles = accounts(dialogue, prefix.turn)
    anchors = {i: t for i, (t, *_) in prefix.anchors}
    matrices, explicit = [], []
    for i, p in enumerate(prefix.posterior):
        domain = dialogue.domains[i]
        kind = rank.slot.slot_type(domain)
        table = (typed[i] if scoped[i] is None else scoped[i]).copy()
        explicit.append(table[:, 0] > 0. if scoped[i] is not None else np.zeros(len(p), dtype=bool))
        if i in roles:
            table[:, :4] = 0.
        for side, role in enumerate(roles.get(i, ())):
            if role is None:
                continue
            values, weight, direct = role
            if len(values) == 1:
                value = next(iter(values))
                if value in domain[2:]:
                    target = domain.index(value)
                    table[:, 2 * side + 1] = weight
                    table[target, 2 * side:2 * side + 2] = weight, 0.
                    if not side and direct:
                        explicit[-1][target] = True
        v = np.arange(len(p))
        relative = np.log(np.maximum(p, shared.FLOOR) / p.max())
        age = 1. / (1. + prefix.turn - anchors[i]) if i in anchors else 0.
        seen = (table[:, :4] > 0.).astype(float)
        common = np.column_stack((relative, p, v == 0, v == 1, seen, table, (v > 1) * age))
        matrices.append(np.column_stack((common, *(common * (kind == name) for name in ('numeric', 'boolean')))))
    return matrices, explicit


def learn(fitting):
    sizes = Counter(d.service for d, _ in fitting)
    groups = {s: k for k, s in enumerate(sorted(sizes))}
    matrix, mass, labels, weights, service = [], [], [], [], []
    for dialogue, prefix in fitting:
        visible = shared.previous.masked(dialogue, prefix.turn)
        x, _ = features(visible, prefix)
        reference = dialogue.turns[prefix.turn].reference
        matrix.extend(x)
        mass.extend(prefix.posterior)
        labels.extend(reference)
        weights.extend([1. / (len(x) * sizes[dialogue.service])] * len(x))
        service.extend([groups[dialogue.service]] * len(x))
    length = [len(p) for p in mass]
    starts = np.r_[0, np.cumsum(length[:-1])]
    x = np.concatenate(matrix)
    data = (x, np.log(np.maximum(np.concatenate(mass), shared.FLOOR)), starts,
            np.repeat(np.arange(len(starts)), length), starts + np.asarray(labels),
            np.asarray(weights), np.asarray(service))
    return (*trial.prior.fit(data, tuple(range(x.shape[1]))), len(labels))


def policies(dialogue, prefix, models, local, pooled, known, weights):
    visible = shared.previous.masked(dialogue, prefix.turn)
    _, _, frozen = branch.collect(visible, prefix, models, local, pooled, known)
    x, evidence = features(visible, prefix)
    posterior = [softmax(np.where(p > 0., np.log(np.maximum(p, shared.FLOOR)) + row @ weights, -np.inf))
                 for p, row in zip(prefix.posterior, x, strict=True)]
    kernels, statistics = [], []
    modes = np.asarray([p.argmax() for p in posterior])
    maxima = np.asarray([p.max() for p in posterior])
    norms = np.asarray([p @ p for p in posterior])
    for i, (_, prior, keep, writes) in prefix.anchors:
        joint, _, _, _ = rank.noisy.joint_readout(prior, keep, writes, rank.RATE)
        p = prefix.posterior[i]
        np.testing.assert_allclose(joint.sum(axis=0), p, atol=1e-12, rtol=0.)
        channel = np.divide(joint, p, out=np.zeros_like(joint), where=p > 0.)
        calibrated = channel * posterior[i]
        response = calibrated.sum(axis=1)
        np.testing.assert_allclose(calibrated.sum(axis=0), posterior[i], atol=1e-12, rtol=0.)
        statistics.append((-rank.noisy.ec2_remaining(calibrated, response, norms.prod() / norms[i]),
                           information(calibrated, response), calibrated.max(axis=1).sum() * maxima.prod() / maxima[i]))
        kernels.append(channel)
    options = [[] for _ in prefix.anchors]
    utility = np.zeros((len(options), 3))
    for event in rank.events(visible, prefix):
        q, value, paid, states = event.field, event.observed, event.paid_slot, event.states
        old_value, old_answers = frozen[q][len(options[q])]
        if old_value != value:
            raise ValueError('Changed the original set or order of read responses')
        old = old_answers[2]
        joint = np.prod([p[states[:, i]] for i, p in enumerate(posterior)], axis=0) * kernels[q][value, states[:, paid]]
        base = int(np.flatnonzero(np.all(states == old, axis=1))[0])
        changed = states != old
        supported = np.column_stack([table[states[:, i]] for i, table in enumerate(evidence)])
        # The targeted alternative only changes slots with explicit new user support.
        # Fresh conflicting evidence should not overwrite another user-backed value.
        prior_supported = np.asarray([table[old[i]] for i, table in enumerate(evidence)])
        allowed = np.all(~changed | (supported & ~prior_supported), axis=1)
        proposed = (base, int(joint.argmax()), int(np.where(allowed, joint, -np.inf).argmax()))
        utility[q] += joint[list(proposed)]
        independent = modes.copy()
        independent[paid] = (posterior[paid] * kernels[q][value]).argmax()
        options[q].append((value, np.vstack((states[list(proposed)], independent))))
    return posterior, options, utility, np.asarray(statistics)


def best_addresses(utility, anchor):
    best = np.round(utility, 14).argmax(axis=0)
    return [int(q) if utility[q, i] > utility[anchor, i] + 1e-12 else anchor for i, q in enumerate(best)]


def choose(utility, anchor):
    best = best_addresses(utility, anchor)
    return dict(zip(MODES, (best[0], anchor, anchor, best[1], best[2]), strict=True))


def evaluate(dialogue, prefix, saved, models, local, pooled, known, weights):
    posterior, options, utility, statistics = policies(dialogue, prefix, models, local, pooled, known, weights)
    address = [[i, t] for i, (t, *_) in prefix.anchors]
    if address != saved['history'] or any(t > prefix.turn for _, t in address):
        raise ValueError('A method changed the legal one-read address set')
    decisions = choose(utility, saved['original'])
    matched = dict(zip(MATCHED, best_addresses(statistics, saved['original']), strict=True))
    score, clean = factual(dialogue, prefix, options)
    np.testing.assert_allclose(score[:, 0], saved['score'], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean[:, 0], saved['clean'])
    truth = dialogue.turns[prefix.turn].reference
    return {'key': saved['key'], 'history': address, 'original': saved['original'], 'controls': saved['controls'],
            'selected': decisions, 'matched': matched, 'statistics': statistics.tolist(),
            'utility': utility.tolist(), 'score': score.tolist(), 'clean': clean.astype(int).tolist(),
            'nll': [-sum(np.log(max(p[y], shared.FLOOR)) for p, y in zip(a, truth, strict=True))
                    for a in (prefix.posterior, posterior)],
            'mode_correct': [all(p.argmax() == y for p, y in zip(a, truth, strict=True)) for a in (prefix.posterior, posterior)]}


def factual(dialogue, prefix, options):
    truth, observations = rank.factual(dialogue, prefix)
    score, clean = [], []
    for returned, observed in zip(options, observations, strict=True):
        responses, states = zip(*returned, strict=True)
        correct = np.all(np.asarray(states) == truth, axis=2)
        exact = correct[responses.index(observed)]
        score.append(rank.RATE * correct.mean(axis=0) + (1. - rank.RATE) * exact)
        clean.append(exact)
    return np.asarray(score), np.asarray(clean)


def run(paths):
    source, numeric, backbone, lock, calibration = map(rank.load, (paths.shared, paths.numeric, paths.backbone,
                                                                    paths.reader_freeze, paths.calibration))
    identity = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (source['stage'] != 'development' or source['source'] != sha(shared.__file__) or lock['model'] != identity['reader']
            or any(source['inputs'][k] != identity[k] for k in INPUTS if k != 'shared')):
        raise ValueError('Expected the pinned SGD reader, development and terminal receipts')
    reader = joblib.load(paths.reader)
    train, dev = [branch.replay.screen.read_split(paths.data/s) for s in ('train', 'dev')]
    train_keys, dev_keys = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if train_keys & dev_keys or train_keys | dev_keys != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Training and development sources overlap or changed')
    frames = list(shared.previous.frame_rows(train[0], reader, calibration))
    if len(frames) != lock['frames'][0]:
        raise ValueError('Supervision roster changed')
    weights, fitted, slot_labels = learn(frames)
    print('Fit', len(frames), 'training frames,', slot_labels, 'slot labels', fitted['objective'], flush=True)
    models, local, pooled = branch.replay.train(paths, reader, calibration, lock, numeric, backbone)
    expected = {tuple(r['key']): r for r in source['records']}
    seen = set(source['reader_training_services'])
    rows = [evaluate(d, p, expected.pop((p.cluster, p.service, p.turn)), models, local, pooled, d.service in seen, weights)
            for d, p in shared.previous.frame_rows(dev[0], reader, calibration)]
    if expected or len(rows) != lock['frames'][1]:
        raise ValueError('Development roster changed')
    for label, panel in (('all', rows), ('unseen', [r for r in rows if r['key'][1] not in seen])):
        print(label, {m: 100. * float(np.mean([r['score'][r['selected'][m]][v] for r in panel])) for m, v in MODES.items()},
              'terminal mode', np.mean([r['mode_correct'] for r in panel], axis=0), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': identity, 'modes': MODES,
                 'reader_training_services': sorted(seen), 'training_frames': len(frames), 'slot_labels': slot_labels,
                 'fit': fitted, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
