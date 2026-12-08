"""Fit no new reader and compare closed-assignment denoising at the frozen read address."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_shared_read_repair as repair
from benchmarks.edit_closure_crosswoz import ARCHIVES, read_split
from benchmarks.edit_closure_entities import log_fields
from benchmarks.edit_closure_open_spans import visible_prefix
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from benchmarks.results.edit_closure_frozen_noise_20261125 import audit
from experiments.io import atomic_json, sha


METHODS = ('frozen', 'closed_only', 'closed_or_open', 'new_names_closed', 'new_names_closed_or_open')
FAMILY = 2 * (len(METHODS)-1) * 2


def claim(prefix, fields, paid, extractor):
    lines = {t: audit.TRANSPORT.old.canonical(s) for t, _, s in prefix}
    declared, offers = audit.parent.rule.earlier.proven_venues(prefix, fields, lines, extractor)
    options = {name for name, supporters in declared.items() if paid in supporters}
    raw = offers.get(paid)
    vocab = extractor.venue_counts[paid[0]]
    name = audit.attributes.normalized_offer(raw, options, vocab) if raw else None
    return lines, options, raw, name


def training(data, paths, models):
    extractor = models[0]
    dialogues, acts, _ = read_split(data, 'train')
    dialogs = {d['dialogue_id']: d for d in dialogues}
    rows = joblib.load(paths.reference)['rows']['train']
    out, fields, snapshots = [], {}, {}
    for r in rows:
        key, turn = r['key']
        paid = r['fields'][r['controls']['frozen']]
        domain, stamp = paid
        assert stamp < turn
        prefix = visible_prefix(dialogs[key], turn)
        lines, options, raw, cooked = claim(prefix, r['fields'], paid, extractor)
        proposed = repair.licensed(cooked, options, extractor.venue_counts[domain], lines[stamp])
        # The clean field value is used exclusively to validate a publicly extracted name.
        step, = [t for t in dialogs[key]['turns'] if int(t['turn_id']) == stamp]
        answer = dict(log_fields(step, acts[key][step['turn_id']]))[domain]
        snapshots.setdefault((key, paid), (prefix, r['fields'], answer))
        if proposed is None:
            continue
        out.append({'key': r['key'], 'read': paid, 'claim': proposed, 'clean_read': answer,
                    'normalized_attribute': raw != cooked, 'speaker': step['speaker']})
        fields.setdefault((key, paid), []).append(proposed == answer)
    assert len(rows) == 1834
    summary = {'frames_seen': len(rows), 'frame_claims': len(out), 'frame_exact': sum(r['claim'] == r['clean_read'] for r in out),
               'field_claims': len(fields), 'field_exact_every_prefix': sum(all(c) for c in fields.values()),
               'dialogues_claimed': len({key for key, _ in fields}),
               'dialogues_with_any_error': len({key for (key, _), flags in fields.items() if not all(flags)})}
    print('Pre-development training claim audit', summary, flush=True)
    shadow, records = simulate_unknown(snapshots, extractor)
    print('Name-disjoint training witness screen', shadow, flush=True)
    return {'summary': summary, 'records': out, 'shadow': shadow, 'shadow_records': records,
            'release': ARCHIVES['train'], 'field_receipts': sha(paths.reference)}


def fold(name):
    return sha256(name.encode()).digest()[0] % 5


def simulate_unknown(snapshots, extractor):
    counts, receipts = Counter(), []
    original_places = extractor.place_names
    for i in range(5):
        held = {name for name in original_places if fold(name) == i}
        vocab = tuple({k: n for k, n in v.items() if fold(k) != i} for v in extractor.venue_counts)
        shadow = audit.TRANSPORT.prior.VenueEvidence(original_places-held, vocab)
        for (key, paid), (prefix, fields, clean) in snapshots.items():
            if fold(clean) != i:
                continue
            assert clean not in shadow.venue_counts[paid[0]]
            lines, options, raw, name = claim(prefix, fields, paid, shadow)
            trusted = repair.corroborated_open_name(name, options, shadow.venue_counts[paid[0]], paid, prefix, lines)
            counts['held_fields'] += 1
            counts['unseen_literal_claims'] += raw is not None and raw not in shadow.venue_counts[paid[0]]
            counts['unseen_literal_exact'] += raw == clean
            counts['corroborated_claims'] += trusted is not None
            counts['corroborated_exact'] += trusted == clean
            if trusted is not None:
                receipts.append({'dialogue': key, 'read': paid, 'fold': i, 'witnessed': trusted, 'clean_read': clean})
    assert counts['held_fields'] == len(snapshots)
    counts['corroborated_dialogues'] = len({r['dialogue'] for r in receipts})
    return dict(counts), receipts


def frame(view, act, frozen, metadata, models):
    assert act['key'] == frozen['key'] and act['read'] == frozen['read']
    (sources, lines, _, normalized, candidates), events = audit.frame_context(view, act, metadata, models)
    paid = tuple(act['read'])
    name = repair.licensed(normalized, candidates, models[0].venue_counts[paid[0]], lines[paid[1]])
    fresh = repair.corroborated_open_name(normalized, candidates, models[0].venue_counts[paid[0]], paid, view[1], lines)
    conditions = ((name, False), (name, True), (name or fresh, False), (name or fresh, True))
    total = np.zeros((len(METHODS), 2))
    delta = np.zeros((len(conditions), 2))
    clean, trace, mass = None, Counter(), 0.
    for event, start, earlier in events:
        if (name is None and fresh is None) or paid not in start.world.plan:
            responses = {event.response: event.weight}
        else:
            responses = defaultdict(float)
            for word in event.alternatives:
                responses[word] += audit.RATE/event.alphabet
            if event.clean is not None:
                responses[event.clean] += 1.-audit.RATE
        assert abs(sum(responses.values())-event.weight) < 1e-12
        before_branch = audit.PAIR.rule.observe(start, event)
        for observation, weight in responses.items():
            current = replace(event, response=observation)
            variants = (start, *(repair.apply(current, start, label, lines, include_open=opened)
                                  for label, opened in conditions))
            # The earlier display is only used for the original null-to-COPY rendering condition.
            shown = [audit.project(plan, current, earlier) for plan in variants]
            scores = []
            for plan, state in zip(variants, shown, strict=True):
                assert plan.world.plan == start.world.plan
                if plan != start:
                    assert all(value == previous for i, (value, previous) in enumerate(zip(state, shown[0], strict=True))
                               if plan.world.plan[i] != paid)
                mask, copies = audit.score(state, plan, current, sources)
                scores.append((int(all(mask)), copies))
            values = np.asarray(scores)
            assert np.all(values[:, 1] == values[0, 1])
            changed = values[1:, 0]-values[0, 0]
            delta[:, 0] += weight*np.maximum(changed, 0.)
            delta[:, 1] += weight*np.maximum(-changed, 0.)
            total += weight*values
            mass += weight
            if event.clean == observation:
                assert clean is None
                clean = scores
            if any(plan != start for plan in variants[1:]):
                touched = tuple(plan != start for plan in variants[1:])
                marker = (touched, tuple(map(int, values[:, 0])), event.clean == observation,
                          tuple(before_branch), *(tuple(state) for state in shown))
                trace[marker] += weight
    assert clean is not None and abs(mass-1.) < 1e-12
    assert list(clean[0]) == frozen['clean'][0]
    np.testing.assert_allclose(total[0], frozen['score'][0], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(total[1:, 0]-total[0, 0], delta[:, 0]-delta[:, 1], atol=1e-12, rtol=0.)
    return {'key': act['key'], 'read': paid, 'endpoints': frozen['endpoints'], 'score': total.tolist(), 'clean': clean,
            'selected_public_name': name, 'corroborated_unseen_name': fresh, 'fix_loss': delta.tolist(),
            'trace': [{'changes': tag[0], 'five_slot_hits': tag[1], 'clean': tag[2], 'response_class_state': tag[3],
                       'states': tag[4:], 'weight': weight} for tag, weight in trace.items()]}


def summarize(group, rows):
    scores = np.asarray([r['score'] for r in rows])
    diffs = scores[:, 1:]-scores[:, :1]
    diffs[np.abs(diffs) < 1e-12] = 0.
    bounds = intervals(rows, diffs, FAMILY).transpose(1, 2, 0)
    heads = len(rows), sum(r['endpoints'] for r in rows)
    counts = (100.*scores.sum(axis=0)/heads).tolist()
    summary = {'frames': heads[0], 'endpoints': heads[1], 'dialogues': len({r['key'][0] for r in rows}),
               'points': dict(zip(METHODS, counts, strict=True)),
               'paired_pp': dict(zip(METHODS[1:], bounds.tolist(), strict=True)),
               'clean_five': dict(zip(METHODS, np.asarray([r['clean'] for r in rows]).sum(axis=0)[:, 0].tolist(), strict=True)),
               'fix_loss': dict(zip(METHODS[1:], np.asarray([r['fix_loss'] for r in rows]).sum(axis=0).tolist(), strict=True)),
               'positive_dialogues': dict(zip(METHODS[1:], [len({r['key'][0] for r in rows if r['fix_loss'][i][0] > 0})
                                                            for i in range(len(METHODS)-1)], strict=True)),
               'negative_dialogues': dict(zip(METHODS[1:], [len({r['key'][0] for r in rows if r['fix_loss'][i][1] > 0})
                                                            for i in range(len(METHODS)-1)], strict=True))}
    print(group, summary, flush=True)
    return summary


def run(data, output):
    paths = Namespace()
    acts, views, frozen, models = audit.load(paths)
    output.mkdir()
    claims = output/'training.json'
    atomic_json(claims, training(data, paths, models))
    freeze = output/'design.json'
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(repair.__file__), 'audit_source': sha(audit.__file__),
                         'baseline': sha(audit.ROOT/'development.json'), 'training': sha(claims), 'read_budget': 1,
                         'noise': audit.RATE, 'family': FAMILY, 'methods': METHODS,
                         'gate': 'strictly positive corrected five-slot lower bound in both views, no losses on any factual read'})
    results = {g: [frame(views.pop(tuple(a['key'])), a, r, g == 'metadata', models)
                   for a, r in zip(series, frozen['records'][g], strict=True)] for g, series in acts.items()}
    assert not views and [len(r) for r in results.values()] == [218, 138]
    report = {g: summarize(g, rows) for g, rows in results.items()}
    choose = {m: all(s['paired_pp'][m][0][1] > 0. for s in report.values())
                 and all(r['clean'][i][0] >= r['clean'][0][0] for rows in results.values() for r in rows)
              for i, m in enumerate(METHODS[1:], 1)}
    atomic_json(output/'development.json', {'stage': 'development', 'records': results, 'summary': report,
                                            'design': sha(freeze), 'gate_pass': choose})
    print('Development gate', choose, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
