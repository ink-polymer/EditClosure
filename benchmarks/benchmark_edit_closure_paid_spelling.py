"""Measure a paid spelling safeguard with the frozen one-read development protocol."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_paid_consensus as prior
from . import edit_closure_paid_spelling as spelling
from .edit_closure_crosswoz import ARCHIVES, read_split
from .edit_closure_entities import canonical, log_fields, release_values
from .edit_closure_open_spans import visible_prefix


choice = prior.choice
METHODS = ('route_agreement', 'spelling_guard')


def training_audit(data, receipts, vocab, patterns):
    """Compare the witnessed name to the actual paid value on the original training roster."""
    raw, acts, _ = read_split(data, 'train')
    dialogues = {d['dialogue_id']: d['turns'] for d in raw}
    nearby = []
    totals = Counter()
    keys = [tuple(r['key']) for r in receipts]
    if len(keys) != len(set(keys)) or len(keys) != 1834:
        raise ValueError('The original training roster changed')
    for entry in receipts:
        dialogue, turn = entry['key']
        domain, stamp = paid = entry['fields'][entry['controls']['frozen']]
        if stamp >= turn:
            raise ValueError('An original training read is no longer legal')
        turns = dialogues[dialogue]
        observed = dict(log_fields(turns[stamp], acts[dialogue][str(stamp)]))[domain]
        prefix = visible_prefix({'turns': turns}, turn)
        request = choice.names.route.normalized_route(prefix, turn)
        name, _ = prior.consensus.proposals(prefix, paid, request, vocab, patterns)
        totals['frames'] += 1
        totals['route_candidates'] += name is not None
        if not spelling.nearby_name(observed, name):
            continue
        reference = release_values(turns[turn])[domain]
        nearby.append({'key': entry['key'], 'read': paid, 'observed': observed, 'public_name': name,
                       'venue_reference': sorted(reference), 'observed_correct': observed in reference,
                       'public_correct': name in reference})
    totals['nearby'] = len(nearby)
    totals['observed_only_correct'] = sum(r['observed_correct'] and not r['public_correct'] for r in nearby)
    totals['public_only_correct'] = sum(r['public_correct'] and not r['observed_correct'] for r in nearby)
    return {'counts': dict(totals), 'nearby': nearby}


def score(view, frozen, vocab, patterns):
    sources, prefix, fields, branches = view
    turn = frozen['key'][1]
    paid = tuple(frozen['read'])
    if paid not in fields or paid[1] >= turn or prefix[-1][0] != turn:
        raise ValueError('The selected read moved outside the legal prefix')
    lines = {t: canonical(text) for t, _, text in prefix}
    request = choice.names.route.normalized_route(prefix, turn)
    witnesses = choice.names.route.witnesses(request, prefix, fields, paid, turn)
    accepted = choice.explicit_venues(prefix, fields, paid, lines)
    name, _ = prior.consensus.proposals(prefix, paid, request, vocab, patterns)
    if name != frozen['proposals'][0]:
        raise ValueError('Public route proposal changed before applying the guard')
    totals = np.zeros((len(METHODS), 2))
    delta = np.zeros(2)
    guarded, mass, clean = 0., 0., None
    protected = []
    probe = prior.current.upstream.previous.observed_score
    for row, initial, evidence, proofs in branches:
        if row.field != paid:
            raise ValueError('An observation used a different read address')
        base = prior.current.upstream.previous.old.baseline.replan(row, initial, prefix, evidence, proofs)
        for event, *plans in choice.cases(row, base, request, witnesses, prefix, fields, accepted, lines):
            proposal = prior.consensus.correct(event, plans[-1], name, lines)
            safe = spelling.correct(event, plans[-1], name, lines)
            values = np.asarray([probe(p, event, event.response, sources) for p in (proposal, safe)])
            if proposal.world.plan != safe.world.plan or values[0, 1] != values[1, 1]:
                raise ValueError('Spelling protection changed the COPY addresses or source count')
            if safe != proposal:
                if safe != plans[-1] or not spelling.nearby_name(event.response, name):
                    raise ValueError('Spelling protection made an unsupported edit')
                guarded += event.weight
                change = values[1, 0] - values[0, 0]
                delta += event.weight * np.asarray([change > 0, change < 0])
                protected.append({'observed': event.response, 'weight': event.weight,
                                  'exact_before_after': values[:, 0].tolist(), 'clean': event.clean is not None})
            totals += event.weight * values
            mass += event.weight
            if event.clean is not None:
                if clean is not None:
                    raise ValueError('A frame has more than one clean read')
                clean = values.tolist()
    if abs(mass - 1.) > 1e-12 or clean is None or clean[0] != frozen['clean'][1]:
        raise ValueError('The exact observation or clean score changed before applying the guard')
    np.testing.assert_allclose(totals[0], frozen['scores'][1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(totals[1, 0] - totals[0, 0], delta[0] - delta[1], atol=1e-12, rtol=0.)
    return {'key': frozen['key'], 'read': paid, 'endpoints': frozen['endpoints'], 'public_name': name,
            'scores': totals.tolist(), 'clean': clean, 'guarded_mass': guarded, 'fix_loss_mass': delta.tolist(),
            'protected': protected}


def summary(groups):
    family = 2 * len(groups)
    output = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'] for r in rows])
        den = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        diff = scores[:, 1:2] - scores[:, :1]
        diff[np.abs(diff) < 1e-12] = 0.
        intervals = prior.current.upstream.previous.old.intervals(rows, diff, family)
        data = {'frames': len(rows), 'endpoints': int(den[1]), 'percent': (100. * scores.sum(axis=0) / den).tolist(),
                'delta_lo_hi_pp': intervals[:, 0].T.tolist(), 'guarded_frames': sum(r['guarded_mass'] > 0. for r in rows),
                'fixed_clean': [r['key'] for r in rows if r['clean'][1][0] > r['clean'][0][0]],
                'lost_clean': [r['key'] for r in rows if r['clean'][1][0] < r['clean'][0][0]]}
        output[group] = data
        print(group, data, flush=True)
    return family, output


def run(paths):
    read = prior.current.upstream.upstream.read_json
    frozen, capture = map(read, (paths.frozen, paths.capture_manifest))
    if (frozen['stage'] != 'development' or frozen['methods'] != list(prior.METHODS)
            or frozen['source'] != sha(prior.__file__) or frozen['implementation'] != sha(prior.consensus.__file__)
            or frozen['parser'] != sha(paths.parser) or frozen['capture'] != sha(paths.capture)
            or capture['capture'] != frozen['capture']):
        raise ValueError('Expected the original single-read development and training inputs')
    vocab = joblib.load(paths.parser)['routes']['vocab']
    patterns = prior.consensus.patterns(vocab)
    receipt = joblib.load(paths.reference)['rows']
    train = training_audit(paths.data, receipt['train'], vocab, patterns)
    print('Training spelling matches', train['counts'], flush=True)
    views = joblib.load(paths.capture)['frames']
    groups = {group: [score(views.pop(tuple(row['key'])), row, vocab, patterns) for row in rows]
              for group, rows in frozen['records'].items()}
    if views or {g: len(rs) for g, rs in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The development roster changed')
    family, output = summary(groups)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(spelling.__file__),
                 'inputs': {**{k: sha(getattr(paths, k)) for k in ('frozen', 'capture', 'parser', 'reference')},
                            'train': ARCHIVES['train']}, 'train_spelling': train, 'family': family,
                 'methods': METHODS, 'results': output, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'frozen', 'capture', 'capture-manifest', 'parser', 'reference', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
