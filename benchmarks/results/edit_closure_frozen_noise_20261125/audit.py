"""Trace residual English five-slot errors on the original frozen read addresses."""

from argparse import ArgumentParser
from collections import Counter
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_destination_attributes as attributes
from benchmarks.edit_closure_open_replan import opening
from benchmarks.results.edit_closure_route_fragment_anchor_20261125 import replay as parent
from experiments.io import atomic_json, sha


ROOT = Path(parent.__file__).parent/'run'
PAIR, TRANSPORT, BOUND, ROUTE = parent.before, parent.raw, parent.bound, parent.route
RATE = .25


def frame_context(view, act, metadata, models):
    """Yield the original final decision on each frozen one-read response class."""
    sources, prefix, fields, _ = view
    key, paid = tuple(act['key']), tuple(act['read'])
    assert paid in fields and all(q[1] < key[1] for q in fields)
    extractor, patterns, rankers, catalog = models
    lines = {t: TRANSPORT.old.canonical(s) for t, _, s in prefix}
    request = act['selected']
    anchors = tuple(tuple(tuple(q) for q in options) for options in act['exact_anchors'])
    (_, options), _ = BOUND.previous.decoder.addressed(prefix, fields, lines, extractor, rankers, catalog)
    evidence = BOUND.candidate.witnesses(prefix, fields, lines, extractor)
    exact = PAIR.rule.evidence(prefix, fields, lines, extractor)
    fallback = PAIR.old.repair.detect(prefix, fields, lines, extractor)
    declared, offers = parent.rule.earlier.proven_venues(prefix, fields, lines, extractor)
    candidates = {n for n, addresses in declared.items() if paid in addresses}
    raw_offer = offers.get(paid)
    normalized = attributes.normalized_offer(raw_offer, candidates, extractor.venue_counts[paid[0]]) if raw_offer else None

    def outcomes():
        events = TRANSPORT.events(view, key, extractor, patterns)
        for event, stem in BOUND.previous.prior.diagnostic.frozen.prior.prior.guarded_plans(
                events, metadata, TRANSPORT.METHODS.index('offered_venue')):
            joined = ROUTE.replan(event, stem, request, anchors, lines, shared_write=True)
            protected = BOUND.guard.conserve(event, stem, joined)
            shared = BOUND.previous.prior.completion.apply(event, protected, options, lines, extractor.venue_counts,
                                                          allow_unwitnessed=True)
            listed = BOUND.previous.decoder.normalize(event, shared, lines, catalog)
            restored = BOUND.candidate.restore(event, listed, request, fields, lines, evidence, catalog,
                                               extractor.venue_counts, typed_peer=True)
            venue = PAIR.old.bound.apply(event, restored, request, fields, lines, aliases=True)
            expanded = PAIR.old.repair.apply(event, venue, fallback, lines, catalog)
            baseline = PAIR.rule.apply(event, expanded, exact, lines, same_values=False, offers=offers)
            assert event.field == paid and opening(baseline.world) in (None, paid)
            assert all(q in fields or q in expanded.world.plan for q in baseline.world.plan if isinstance(q, tuple))
            yield event, baseline, PAIR.rule.observe(venue, event)

    return (sources, lines, raw_offer, normalized, candidates), outcomes()


def score(values, plan, event, sources):
    signature = ROUTE.public.source_signature(plan.world)
    hits = tuple(a in b for a, b in zip(values, event.reference, strict=True))
    copies = sum(a == b and b >= 0 for a, b in zip(signature, sources, strict=True))
    return hits, copies


def project(plan, event, earlier):
    return PAIR.project(earlier, PAIR.rule.observe(plan, event), plan.world.plan, event.field, event.response)


def audit_frame(view, act, frozen, metadata, models):
    assert act['key'] == frozen['key'] and act['read'] == frozen['read']
    (sources, lines, raw_offer, name, candidates), events = frame_context(view, act, metadata, models)
    branches = list(events)
    (clean_event, clean_plan, clean_earlier), = [row for row in branches if row[0].clean is not None]
    clean_shown = project(clean_plan, clean_event, clean_earlier)
    clean_correct, clean_source = score(clean_shown, clean_plan, clean_event, sources)
    assert (int(all(clean_correct)), clean_source) == tuple(frozen['clean'][0])
    received = [word for event, _, _ in branches for word in event.alternatives]
    assert len(received) == len(set(received)) == clean_event.alphabet
    assert abs(sum(event.weight for event, _, _ in branches)-1.) < 1e-12

    losses, masks, fixes = Counter(), Counter(), []
    archived = np.zeros(2)
    for event, plan, earlier in branches:
        shown = project(plan, event, earlier)
        correct, copies = score(shown, plan, event, sources)
        archived += event.weight*np.asarray((int(all(correct)), copies))
        if all(correct):
            continue
        wrong = tuple(i for i, hit in enumerate(correct) if not hit)
        paid_slots = tuple(i for i, atom in enumerate(plan.world.plan) if atom == event.field)
        open_slots = tuple(i for i in paid_slots if opening(plan.world) == event.field and shown[i] == event.response)
        if not all(clean_correct):
            category = 'also_fails_clean'
        elif set(wrong) <= set(open_slots):
            category = 'only_open_paid_slots'
        elif set(wrong) <= set(paid_slots):
            category = 'only_closed_paid_slots'
        elif clean_plan.world.plan != plan.world.plan:
            category = 'other_slots_plan_changed'
        else:
            category = 'other_slots_same_plan'
        losses[category] += event.weight
        masks[''.join(str(i) for i in wrong)] += event.weight
        if all(clean_correct):
            fixes.append({'weight': event.weight, 'response': event.response, 'width': len(event.alternatives),
                          'correct_slots_open_value_oracle': all(clean_event.response in event.reference[i] for i in wrong)
                          and set(wrong) <= set(open_slots), 'category': category, 'plan': plan.world.plan,
                          'opened': opening(plan.world), 'display': shown, 'wrong': wrong, 'renderings': plan.renderings})
    np.testing.assert_allclose(archived, frozen['score'][0], atol=1e-12, rtol=0.)
    assert abs(sum(losses.values())-1.+archived[0]) < 1e-12
    return {'key': act['key'], 'read': act['read'], 'endpoints': frozen['endpoints'], 'score': archived.tolist(),
            'name_in_paid_turn': lines[clean_event.field[1]], 'typed_names_in_paid_turn': sorted(candidates),
            'raw_offer': raw_offer, 'normalized_offer': name, 'clean_read': clean_event.response,
            'clean_plan': clean_plan.world.plan, 'clean_display': clean_shown, 'loss': dict(losses),
            'error_masks': dict(masks), 'clean_correct': all(clean_correct), 'clean_error': [i for i, v in enumerate(clean_correct) if not v],
            'reference': [sorted(label) for label in clean_event.reference], 'noise_errors_when_clean_correct': fixes}


def load(paths):
    PAIR.old.base.artifacts(paths)
    seal = parent.read(ROOT/'freeze.json')
    assert seal['source'] == sha(parent.__file__) and seal['rule'] == sha(parent.rule.__file__)
    assert seal['development'] == sha(ROOT/'development.json') and seal['noise'] == RATE and seal['read_budget'] == 1
    configs = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = TRANSPORT.prior.VenueEvidence(configs['places'], configs['vocab'])
    patterns = TRANSPORT.old.prior.consensus.patterns(extractor.venue_counts)
    models = (extractor, patterns, joblib.load(paths.venues)['models'], parent.read(paths.catalog)['catalog'])
    acts = json.loads(decompress(paths.act_dev.read_bytes()))['records']
    views = joblib.load(paths.capture)['frames']
    baseline = parent.read(ROOT/'development.json')
    return acts, views, baseline, models


def run(paths):
    acts, views, baseline, models = load(paths)
    result = {}
    for group, series in acts.items():
        records = [audit_frame(views.pop(tuple(act['key'])), act, frozen, group == 'metadata', models)
                   for act, frozen in zip(series, baseline['records'][group], strict=True)]
        assert len(records) == (218 if group == 'ordinary' else 138)
        losses, masks = Counter(), Counter()
        for frame in records:
            losses.update(frame['loss'])
            masks.update(frame['error_masks'])
        result[group] = {'loss': dict(losses), 'error_masks': dict(masks), 'records': records}
        print(group, 'weighted errors', losses, 'error masks', masks.most_common(12), flush=True)
    assert not views
    atomic_json(paths.output, {'stage': 'development_noise_audit', 'source': sha(__file__),
                               'original': sha(ROOT/'freeze.json'), 'capture': sha(paths.capture),
                               'read_budget': 1, 'noise': RATE, 'result': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args())
