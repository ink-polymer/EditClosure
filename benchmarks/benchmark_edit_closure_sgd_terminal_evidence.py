"""Train and evaluate a matched SGD terminal ranker using causal evidence contrasts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_terminal_audit as audit
from . import edit_closure_sgd_evidence as evidence


rank, robust = audit.rank, audit.robust
OLD = rank.FIT_COLUMNS[-1]
TEXT = tuple(range(len(OLD), len(OLD) + 10))
READ = tuple(range(len(OLD) + 10, len(OLD) + len(evidence.FEATURES)))
LINEAR = ('frozen', 'evidence', 'text_evidence', 'read_evidence')
FROZEN_ODDS_LIMIT = np.log(2.)
MODES = (*LINEAR, 'tree_hybrid', 'tree_only', 'tree_margin', 'service_routed')


def design(dialogue, prefix, event, factors, public):
    logp, x = rank.state_features(dialogue, event, factors)
    return logp, np.column_stack((x[:, OLD], evidence.state_features(prefix, event, public)))


def training_rows(fitting, local):
    partitions = defaultdict(list)
    for d, p in fitting:
        partitions[d.service].append((d, p))
    features, bases, sizes, labels, mass, groups = [], [], [], [], [], []
    receipts = {}
    for idx, (name, frames) in enumerate(sorted(partitions.items())):
        weights, offered = [], 0
        for dialogue, prefix in frames:
            target, factual = rank.factual(dialogue, prefix)
            public = evidence.public_evidence(dialogue, prefix.turn)
            for event in rank.events(dialogue, prefix):
                offered += 1
                hit, = np.nonzero(np.all(event.states == target, axis=1))
                if not len(hit) or len(event.states) == 1:
                    continue
                q = event.field
                weight = rank.RATE / (len(prefix.anchors[q][1][1]) - 2) + (1. - rank.RATE) * (event.observed == factual[q])
                logp, x = design(dialogue, prefix, event, local, public)
                features.append(x)
                bases.append(logp)
                sizes.append(len(x))
                labels.append(int(hit[0]))
                weights.append(weight / len(factual))
        counts = len(weights)
        mass.extend(np.asarray(weights) / sum(weights))
        groups.extend([idx] * counts)
        receipts[name] = {'frames': len(frames), 'menus': counts, 'possible': offered}
    start = np.r_[0, np.cumsum(sizes[:-1])]
    samples = (np.concatenate(features), np.concatenate(bases), start, np.repeat(np.arange(len(start)), sizes),
               start + labels, np.asarray(mass), np.asarray(groups))
    return samples, receipts


def fit(samples, columns):
    features, base, start, segment, target, weights, groups = samples
    x = np.ascontiguousarray(features[:, columns])
    origin = np.zeros(x.shape[1])
    zero, _ = robust.conditional(origin, x, base, start, segment, target)
    reference = np.bincount(groups, zero * weights)

    def objective(theta):
        loss, posterior = robust.conditional(theta, x, base, start, segment, target)
        excess = np.bincount(groups, (loss - zero) * weights)
        influence = softmax(excess / robust.TEMPERATURE)
        f = robust.TEMPERATURE * (logsumexp(excess / robust.TEMPERATURE) - np.log(len(excess)))
        reweighted = weights * influence[groups]
        residual = posterior * reweighted[segment]
        residual[target] -= reweighted
        return f + .5 * rank.RIDGE * (theta @ theta), x.T @ residual + rank.RIDGE * theta

    result = minimize(objective, origin, method='L-BFGS-B', jac=True, options={'maxiter': 150})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'Terminal evidence fit failed: {result.message}')
    final = np.zeros(features.shape[1])
    final[list(columns)] = result.x
    losses, _ = robust.conditional(result.x, x, base, start, segment, target)
    excess = np.bincount(groups, losses * weights) - reference
    return final, {'weights': final.tolist(), 'objective': float(result.fun), 'worst_service_excess_nll': float(excess.max())}


def tree_inputs(x, base, start, segment, coefficient):
    previous = base + x @ coefficient
    strongest = np.maximum.reduceat(previous, start)
    logs = previous - strongest[segment]
    confidence = 1. / np.add.reduceat(np.exp(logs), start)
    count = np.diff(np.r_[start, len(x)])[segment]
    return np.column_stack((x, base, base[start[segment]], base - base[start[segment]], previous,
                            (previous == strongest[segment]), confidence[segment], count,
                            np.arange(len(x)) == start[segment])).astype(np.float32)


def fit_tree(samples, coefficient):
    x, base, start, segment, target, weights, _ = samples
    design = tree_inputs(x, base, start, segment, coefficient)
    label = np.zeros(len(x), dtype=bool)
    label[target] = True
    size = np.diff(np.r_[start, len(x)])
    event_weight = weights * (len(weights) / weights.sum())
    weight = .5 * event_weight[segment] / (size[segment] - 1)
    weight[target] = .5 * event_weight
    model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=15, min_samples_leaf=100,
                                            learning_rate=.06, l2_regularization=3., early_stopping=False,
                                            random_state=64017)
    return model.fit(design, label, sample_weight=weight)


def evaluate(dialogue, prefix, earlier, audit_row, coefficients, tree, local, pooled, seen):
    history = [[i, t] for i, (t, *_) in prefix.anchors]
    if history != earlier['history'] or history != audit_row['history'] or any(t > prefix.turn for _, t in history):
        raise ValueError('The reader candidate set changed')
    field = earlier['selected'][audit.POLICY]
    if field != audit_row['chosen']:
        raise ValueError('The fixed one-read address changed')
    public = evidence.public_evidence(dialogue, prefix.turn)
    factors, _ = robust.schema_backoff(dialogue, local, pooled)
    target, observed = rank.factual(dialogue, prefix)
    shape = (len(history), len(MODES))
    result, gains, losses = (np.zeros(shape) for _ in range(3))
    clean = np.full(shape, -1, dtype=int)
    events = list(rank.events(dialogue, prefix))
    designs = [design(dialogue, prefix, event, factors, public) for event in events]
    size = [len(logp) for logp, _ in designs]
    start = np.r_[0, np.cumsum(size[:-1])]
    segment = np.repeat(np.arange(len(start)), size)
    logp = np.concatenate([v for v, _ in designs])
    x = np.concatenate([v for _, v in designs])
    linear = logp[:, None] + x @ coefficients.T
    scores = tree.decision_function(tree_inputs(x, logp, start, segment, coefficients[0]))
    logits = np.column_stack((linear, linear[:, 0] + .5 * scores, scores))
    for event, local_scores in zip(events, np.split(logits, start[1:]), strict=True):
        q = event.field
        selected = local_scores.argmax(axis=0)
        original, tree_best = selected[0], selected[-1]
        odds = local_scores[original, 0] - local_scores[tree_best, 0]
        margin_choice = tree_best if odds <= FROZEN_ODDS_LIMIT else original
        selected = np.r_[selected, margin_choice, selected[2] if seen else tree_best]
        hit = np.all(event.states[selected] == target, axis=1)
        exact = event.observed == observed[q]
        weight = rank.RATE / (len(prefix.anchors[q][1][1]) - 2) + (1. - rank.RATE) * exact
        result[q] += weight * hit
        gains[q] += weight * (hit > hit[0])
        losses[q] += weight * (hit < hit[0])
        if exact:
            clean[q] = hit
    np.testing.assert_allclose(result[:, 0], earlier['expected'], rtol=0., atol=1e-12)
    np.testing.assert_array_equal(clean[:, 0], earlier['clean'])
    np.testing.assert_allclose(result - result[:, :1], gains - losses, rtol=0., atol=1e-12)
    bound = np.asarray(audit_row['mass_by_address'])[:, :2].sum(axis=1)
    if (clean < 0).any() or (result > bound[:, None] + 1e-12).any():
        raise ValueError('A decoder omitted the factual response or left the original candidate space')
    return {'key': earlier['key'], 'history': history, 'chosen': field, 'scores': result.tolist(), 'clean': clean.tolist(),
            'gains': gains.tolist(), 'losses': losses.tolist(), 'controls': earlier['controls']}


def run(paths):
    read = rank.load
    prior, diagnosis, terminal, calibration, lock = map(read, (paths.realized, paths.audit, paths.robust, paths.calibration, paths.reader_freeze))
    digests = {key: sha(getattr(paths, key)) for key in ('realized', 'audit', 'robust', 'calibration', 'reader', 'reader_freeze')}
    if (prior['source'] != sha(audit.frozen.__file__) or diagnosis['source'] != sha(audit.__file__)
            or diagnosis['policy'] != audit.POLICY or terminal['source'] != sha(robust.__file__)
            or any(diagnosis['inputs'][k] != digests[k] for k in ('realized', 'robust', 'calibration', 'reader', 'reader_freeze'))
            or lock['model'] != digests['reader']):
        raise ValueError('Expected the original reader, state decoder and acquisition ledger')
    model = joblib.load(paths.reader)
    train, dev = [rank.read_split(paths.data / split) for split in ('train', 'dev')]
    a, b = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if a & b or a | b != set(model['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Training and development changed or overlap')

    def frames(part):
        for d, edits in rank.plans(part[0], model['hasher'], model['reader']):
            program = rank.retention.decoder(d, edits, calibration)
            for p in rank.slot.snapshots(d, program, calibration['floor'], history=True):
                yield d, p

    fitting = list(frames(train))
    if len(fitting) != lock['frames'][0]:
        raise ValueError('Training decision roster changed')
    local, pooled = rank.train_relations(fitting), robust.schema_counts(fitting)
    samples, receipts = training_rows(fitting, local)
    if receipts != terminal['training']:
        raise ValueError('The new rankers changed the original supervision menus')
    train_cols = tuple(range(len(OLD)))
    models, fits = [], {}
    for name, extra in zip(LINEAR, ((), (*TEXT, *READ), TEXT, READ), strict=True):
        coefficients, metadata = fit(samples, (*train_cols, *extra))
        models.append(coefficients)
        fits[name] = metadata
        print(name, 'menus', sum(v['menus'] for v in receipts.values()), 'objective', metadata['objective'],
              'worst excess NLL', metadata['worst_service_excess_nll'], flush=True)
    expected = np.asarray(terminal['fit']['robust']['weights'])[list(OLD)]
    np.testing.assert_allclose(models[0][:len(OLD)], expected, rtol=0., atol=3e-6)
    models[0][:len(OLD)] = expected
    fits['frozen']['weights'] = models[0].tolist()
    coefficients = np.asarray(models)
    tree = fit_tree(samples, coefficients[0])
    print('Nonlinear ranker', int(tree.n_iter_), 'iterations over', len(samples[0]), 'candidate states', flush=True)
    archived = {tuple(r['key']): r for r in prior['records']}
    checked = {tuple(r['key']): r for rows in diagnosis['records'].values() for r in rows}
    rows = []
    mask = set(terminal['reader_training_services'])
    for d, p in frames(dev):
        key = p.cluster, p.service, p.turn
        rows.append(evaluate(d, p, archived.pop(key), checked.pop(key), coefficients, tree, local, pooled, d.service in mask))
    if archived or checked or len(rows) != lock['frames'][1]:
        raise ValueError('Development decision roster changed')
    for label, subset in (('all', rows), ('unseen', [r for r in rows if r['key'][1] not in mask])):
        values = np.asarray([r['scores'][r['chosen']] for r in subset])
        print(label, len(subset), (100. * values.mean(axis=0)).tolist(), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(evidence.__file__),
                 'inputs': digests, 'rate': rank.RATE, 'policy': audit.POLICY, 'modes': MODES,
                 'feature_names': evidence.FEATURES, 'training': receipts, 'fits': fits,
                 'tree': {'iterations': int(tree.n_iter_), 'hybrid_weight': .5, 'candidate_states': len(samples[0]),
                          'frozen_odds_limit': 2., 'known_service_mode': 'text_evidence', 'unseen_service_mode': 'tree_only'},
                 'reader_training_services': sorted(mask), 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'realized', 'audit', 'robust', 'calibration', 'reader', 'reader-freeze', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
