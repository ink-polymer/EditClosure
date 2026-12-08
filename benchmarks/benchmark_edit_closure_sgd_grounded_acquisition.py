"""Choose one SGD address using the actual terminal policy's hypothetical outputs."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logsumexp

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_numeric_screen as replay
from . import edit_closure_sgd_compound_units as compounds


trial, rank = replay.trial, replay.trial.rank
MARGIN = trial.prior.audit.frozen.MARGIN
METHODS = ('fixed', 'ec2', 'mi', 'analytic', 'original', 'generative', 'reweighted', 'agreement', 'guarded_agreement')
INPUTS = ('development', 'backbone', 'reader', 'reader_freeze', 'calibration', 'realized', 'robust')


def choose(forecast, anchor, constant):
    gain = forecast - forecast[anchor]
    # If two reads always return the same state, their action is equivalent.
    if constant[anchor] is not None:
        gain[[v == constant[anchor] for v in constant]] = 0.
    chosen = []
    for utility, threshold in ((gain[:, 0], 0.), (gain[:, 1], 0.), (gain.min(axis=1), 0.), (gain.min(axis=1), MARGIN)):
        best = int(np.round(utility, 14).argmax())
        chosen.append(best if utility[best] > max(1e-12, threshold) else anchor)
    return tuple(chosen)


def predictions(dialogue, prefix, models, local, pooled, known):
    tables = trial.text_tables(dialogue, prefix.turn)
    declared = compounds.evidence(dialogue, prefix.turn, tables[-1])
    factors, _ = trial.robust.schema_backoff(dialogue, local, pooled)
    events = list(rank.events(dialogue, prefix))
    decisions = trial.decisions(dialogue, prefix, events, tables, models, factors, known)
    for event, outcomes in zip(events, decisions, strict=True):
        base, grounded = outcomes[0], outcomes[4]
        corrected = compounds.select(event.states, base, grounded, declared)
        logp, matrix = trial.prior.design(dialogue, prefix, event, factors, tables[1])
        reweighted = logp + matrix @ models[2]
        log_scale = logsumexp(logp) - logsumexp(reweighted)
        confidence = np.column_stack((np.exp(logp), np.exp(reweighted + log_scale)))
        yield event, event.states[[base, grounded, corrected]], confidence[[grounded, corrected]]


def collect(dialogue, prefix, models, local, pooled, known):
    """Keep hypotheses and choices independent of the later-observed value."""
    field_count = len(prefix.anchors)
    forecast = np.zeros((field_count, 2, 2))
    cases = [[] for _ in prefix.anchors]
    mass = np.zeros(field_count)
    for event, states, probability in predictions(dialogue, prefix, models, local, pooled, known):
        q = event.field
        mass[q] += event.mass
        forecast[q] += event.mass * probability
        cases[q].append((event.observed, states))
    np.testing.assert_allclose(mass, 1., atol=1e-12, rtol=0.)
    constants = []
    for version in (1, 2):
        values = []
        for options in cases:
            signatures = {tuple(int(v) for v in state[version]) for _, state in options}
            values.append(next(iter(signatures)) if len(signatures) == 1 else None)
        constants.append(values)
    return forecast, constants, cases


def fact_scores(dialogue, prefix, cases):
    reference, receipts = rank.factual(dialogue, prefix)
    scores, clean, harm = (np.zeros((len(cases), 3)) for _ in range(3))
    for q, options in enumerate(cases):
        for sample, state in options:
            correct = np.all(state == reference, axis=1)
            factual = sample == receipts[q]
            weight = rank.RATE / len(options) + (1. - rank.RATE) * factual
            scores[q] += weight * correct
            harm[q] += weight * (correct < correct[0])
            if factual:
                clean[q] = correct
    return scores, clean, harm


def evaluate(dialogue, prefix, frozen, addresses, models, local, pooled, known):
    history = [[i, t] for i, (t, *_) in prefix.anchors]
    if history != frozen['history'] or any(t > prefix.turn for _, t in history):
        raise ValueError('The eligible address set moved')
    address = frozen['chosen']
    public, constant, cases = collect(dialogue, prefix, models, local, pooled, known)
    choices = [dict(zip(METHODS, (*(addresses[m] for m in METHODS[:4]), address,
                                  *choose(public[:, i], address, constant[i])), strict=True)) for i in (0, 1)]
    scores, clean, harm = fact_scores(dialogue, prefix, cases)
    old_modes = (0, trial.MODES.index('grounded'))
    np.testing.assert_allclose(scores[address, :2], [frozen['scores'][k] for k in old_modes], rtol=0., atol=1e-12)
    np.testing.assert_array_equal(clean[address, :2], [frozen['clean'][k] for k in old_modes])
    return {'key': frozen['key'], 'history': history, 'original': address, 'forecast': public.tolist(), 'constant': constant,
            'scores': scores.tolist(), 'clean': clean.astype(int).tolist(), 'harm': harm.tolist(), 'choices': choices}


def run(paths):
    archive, previous, reader_lock, calibration, realized, robust = map(
        replay.screen.read, (paths.development, paths.backbone, paths.reader_freeze, paths.calibration, paths.realized, paths.robust))
    identity = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (archive['stage'] != realized['stage'] or archive['stage'] != 'development'
            or archive['source'] != sha(trial.__file__) or archive['implementation'] != sha(trial.grounding.__file__)
            or any(archive['inputs'][k] != identity[k] for k in ('reader', 'reader_freeze', 'calibration'))
            or archive['inputs']['previous'] != identity['backbone'] or reader_lock['model'] != identity['reader']
            or realized['inputs']['robust'] != identity['robust'] or previous['inputs']['realized'] != identity['realized']
            or previous['inputs']['robust'] != identity['robust']):
        raise ValueError('Expected the original reader, terminal model and acquisition receipts')
    reader = joblib.load(paths.reader)
    models, local, pooled = replay.train(paths, reader, calibration, reader_lock, archive, previous)
    print('Rebuilt the terminal model using the pinned training labels', flush=True)
    dev, _, stamp = replay.screen.read_split(paths.data/'dev')
    if stamp != reader_lock['datasets'][1]:
        raise ValueError('Pinned development split changed')
    inputs = {tuple(r['key']): r for r in archive['records']}
    addresses = {tuple(r['key']): r for r in robust['records']}
    original = {tuple(r['key']): r for r in realized['records']}
    seen = set(archive['reader_training_services'])
    rows = []
    for d, edits in rank.plans(dev, reader['hasher'], reader['reader']):
        program = rank.retention.decoder(d, edits, calibration)
        for p in rank.slot.snapshots(d, program, calibration['floor'], history=True):
            key = p.cluster, p.service, p.turn
            archived, choices, fixed = inputs.pop(key), addresses.pop(key), original.pop(key)
            if choices['history'] != archived['history'] or archived['chosen'] != fixed['selected'][trial.prior.audit.POLICY]:
                raise ValueError('Merged acquisition receipts do not match the original frame')
            rows.append(evaluate(d, p, archived, choices['shared_choices'], models, local, pooled, d.service in seen))
    if inputs or addresses or original or len(rows) != reader_lock['frames'][1]:
        raise ValueError('Changed the development roster')
    panels = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen], 'unseen': [r for r in rows if r['key'][1] not in seen]}
    for name, panel in panels.items():
        for k, v in enumerate(('grounded', 'compound_guard'), 1):
            result = np.asarray([[r['scores'][r['choices'][k - 1][m]][k] for m in METHODS] for r in panel])
            n = np.mean([max(s[k] for s in row['scores']) for row in panel])
            print(name, v, len(panel), dict(zip(METHODS, (100. * result.mean(axis=0)).tolist(), strict=True)), 'oracle', 100. * n, flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(compounds.__file__),
                'inputs': identity, 'methods': METHODS, 'margin': MARGIN, 'states': ('frozen', 'grounded', 'compound_guard'),
                'reader_training_services': sorted(seen), 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for field in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + field.replace('_', '-'), dest=field, type=Path, required=True)
    run(cli.parse_args())
