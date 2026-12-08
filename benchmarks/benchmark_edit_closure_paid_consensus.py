"""Exact development replay for public consensus on the one paid assignment."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_public_choice as current
from . import edit_closure_paid_consensus as consensus
from .edit_closure_entities import canonical


choice = current.choice
METHODS = ('prior', *consensus.ARMS)


def score(view, frozen, vocab, patterns):
    sources, prefix, fields, branches = view
    turn = frozen['key'][1]
    paid = tuple(frozen['read'])
    if paid not in fields or paid[1] >= turn or prefix[-1][0] != turn:
        raise ValueError('The frozen single read is not legal')
    lines = {t: canonical(text) for t, _, text in prefix}
    request = choice.names.route.normalized_route(prefix, turn)
    witnesses = choice.names.route.witnesses(request, prefix, fields, paid, turn)
    accepted = choice.explicit_venues(prefix, fields, paid, lines)
    route, repeat = consensus.proposals(prefix, paid, request, vocab, patterns)
    agreed = (route or repeat) if not (route and repeat and route != repeat) else None
    totals = np.zeros((len(METHODS), 2))
    coverage = np.zeros(len(METHODS))
    fixes, losses = np.zeros(len(METHODS)), np.zeros(len(METHODS))
    mass, clean = 0., None
    probe = current.upstream.previous.observed_score
    for row, initial, evidence, proofs in branches:
        if row.field != paid:
            raise ValueError('A branch changed the paid address')
        base = current.upstream.previous.old.baseline.replan(row, initial, prefix, evidence, proofs)
        for event, *plans in choice.cases(row, base, request, witnesses, prefix, fields, accepted, lines):
            prior = plans[-1]
            methods = (prior, *(consensus.correct(event, prior, name, lines) for name in (route, repeat, agreed)))
            values = np.asarray([probe(plan, event, event.response, sources) for plan in methods])
            if any(plan.world.plan != prior.world.plan for plan in methods) or np.any(values[:, 1] != values[0, 1]):
                raise ValueError('Paid assignment correction changed a COPY address or source score')
            totals += event.weight * values
            mass += event.weight
            coverage += event.weight * np.asarray([other != prior for other in methods])
            fixes += event.weight * (values[:, 0] > values[0, 0])
            losses += event.weight * (values[:, 0] < values[0, 0])
            if event.clean is not None:
                if clean is not None:
                    raise ValueError('A frame has two clean observations')
                clean = values.tolist()
    if abs(mass - 1.) > 1e-12 or clean is None or clean[0] != frozen['clean'][-1]:
        raise ValueError('The original observation and scoring protocol changed')
    np.testing.assert_allclose(totals[0], frozen['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(totals[:, 0] - totals[0, 0], fixes - losses, atol=1e-12, rtol=0.)
    return {'key': frozen['key'], 'read': paid, 'endpoints': frozen['endpoints'], 'proposals': [route, repeat, agreed],
            'scores': totals.tolist(), 'clean': clean, 'changed_mass': coverage.tolist(), 'fix_mass': fixes.tolist(),
            'loss_mass': losses.tolist()}


def summarize(groups):
    family = len(groups) * len(consensus.ARMS) * 2
    output = {}
    for group, rows in groups.items():
        values = np.asarray([r['scores'] for r in rows])
        delta = values[:, 1:] - values[:, :1]
        delta[np.abs(delta) < 1e-12] = 0.
        bands = current.upstream.previous.old.intervals(rows, delta, family)
        denom = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        arms = {}
        for method, name in enumerate(consensus.ARMS, 1):
            result = {'percent': (100. * values[:, method].sum(axis=0) / denom).tolist(),
                      'delta_lo_hi_pp': bands[:, method - 1].T.tolist(),
                      'changed_dialogues': len({r['key'][0] for r in rows if r['changed_mass'][method] > 0.}),
                      'fix_dialogues': len({r['key'][0] for r in rows if r['fix_mass'][method] > 0.}),
                      'loss_dialogues': len({r['key'][0] for r in rows if r['loss_mass'][method] > 0.}),
                      'fixed_clean': [r['key'] for r in rows if r['clean'][method][0] > r['clean'][0][0]],
                      'lost_clean': [r['key'] for r in rows if r['clean'][method][0] < r['clean'][0][0]]}
            arms[name] = result
            print(group, name, result, flush=True)
        output[group] = {'frames': len(rows), 'endpoints': int(denom[1]), 'results': arms}
    return family, output


def run(paths):
    read = current.upstream.upstream.read_json
    frozen, capture = map(read, (paths.frozen, paths.capture_manifest))
    if (frozen['stage'] != 'development' or frozen['source'] != sha(current.__file__)
            or frozen['implementation'] != sha(choice.__file__) or capture['capture'] != sha(paths.capture)):
        raise ValueError('Expected an exact-development archive and its pinned branches')
    vocab = joblib.load(paths.parser)['routes']['vocab']
    patterns = consensus.patterns(vocab)
    views = joblib.load(paths.capture)['frames']
    groups = {group: [score(views.pop(tuple(row['key'])), row, vocab, patterns) for row in rows]
              for group, rows in frozen['records'].items()}
    if views or {g: len(rs) for g, rs in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The development roster changed')
    family, output = summarize(groups)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(consensus.__file__),
                 'frozen': sha(paths.frozen), 'capture': sha(paths.capture), 'parser': sha(paths.parser), 'family': family,
                 'methods': METHODS, 'results': output, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('frozen', 'capture', 'capture-manifest', 'parser', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
