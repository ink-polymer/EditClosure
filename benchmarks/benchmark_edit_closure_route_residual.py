"""Locate development errors after source-safe alias conservation."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_act_alias_guard as frozen
from .edit_closure_open_replan import materialize


route, trial, guard = frozen.route, frozen.trial, frozen.guard
SLOTS = ('hotel', 'restaurant', 'attraction', 'pickup', 'dropoff')
STATUSES = ('correct', 'complete_candidate', 'recombinable', 'shared_binding_conflict', 'missing_slot_value')


@dataclass(frozen=True)
class View:
    output: tuple
    raw: tuple
    plan: tuple

    @classmethod
    def observed(cls, plan, event):
        raw = materialize(plan.world, event.field, event.response)
        return cls(plan.render(raw), raw, plan.world.plan)

    def bindings(self):
        return zip(self.plan, self.raw, self.output, strict=True)


def reachability(fitted, panel, reference):
    """Separate the absence of a displayed value from an inconsistent shared assignment."""
    if all(v in targets for v, targets in zip(fitted.output, reference, strict=True)):
        return 'correct', ()
    if any(all(v in t for v, t in zip(view.output, reference, strict=True)) for view in panel):
        return 'complete_candidate', ()
    slots = [set() for _ in SLOTS]
    for candidate in panel:
        for options, (atom, raw, value), targets in zip(slots, candidate.bindings(), reference, strict=True):
            if value in targets:
                options.add((atom, raw))
    missing = tuple(slot for slot, choices in zip(SLOTS, slots, strict=True) if not choices)
    if missing:
        return 'missing_slot_value', missing
    slots.sort(key=len)

    def closed(i, assignments):
        if i == len(slots):
            return True
        for atom, raw in slots[i]:
            if not isinstance(atom, tuple):
                if closed(i + 1, assignments):
                    return True
            elif atom not in assignments or assignments[atom] == raw:
                if closed(i + 1, {**assignments, atom: raw}):
                    return True
        return False

    return ('recombinable' if closed(0, {}) else 'shared_binding_conflict'), ()


def frame(view, row, signed, metadata, extractor, patterns):
    sources, prefix, fields, _ = view
    key = tuple(row['key'])
    lines = {t: trial.old.canonical(line) for t, _, line in prefix}
    request = row['selected']
    anchors = tuple(tuple(tuple(q) for q in slot) for slot in row['exact_anchors'])
    text = row['text']
    text_anchors = route.exact_witnesses(text, fields, lines)
    total = np.zeros(2)
    status, missing, masks = Counter(), Counter(), Counter()
    clean = None
    for event, plans in trial.events(view, key, extractor, patterns):
        if event.field != tuple(row['read']) or event.field[1] >= key[1]:
            raise ValueError(f'The original paid read changed at {key}')
        base = plans[0 if metadata else trial.METHODS.index('offered_venue')]
        selected = route.replan(event, base, request, anchors, lines, shared_write=True)
        fitted = guard.conserve(event, base, selected)
        alternatives = (*plans, selected, route.replan(event, base, request, anchors, lines),
                        route.replan(event, base, text, text_anchors, lines, shared_write=True))
        signatures = route.public.source_signature(fitted.world)
        current = View.observed(fitted, event)
        source_count = sum(a == b and b >= 0 for a, b in zip(signatures, sources, strict=True))
        if all(v in allowed for v, allowed in zip(current.output, event.reference, strict=True)):
            state, absent = 'correct', ()
        else:
            allowed = [View.observed(p, event) for p in alternatives
                       if all(a < 0 or a == b for a, b in zip(signatures, route.public.source_signature(p.world), strict=True))]
            state, absent = reachability(current, [current, *allowed], event.reference)
            names = tuple(slot for slot, v, targets in zip(SLOTS, current.output, event.reference, strict=True) if v not in targets)
            masks['+'.join(names)] += event.weight
        result = np.array([int(state == 'correct'), source_count])
        total += event.weight * result
        status[state] += event.weight
        for slot in absent:
            missing[slot] += event.weight
        if event.clean is not None:
            if clean is not None:
                raise ValueError(f'Duplicate clean response at {key}')
            clean = {'output': current.output, 'plan': current.plan,
                     'reference': [sorted(values) for values in event.reference],
                     'sources': sources, 'predicted_sources': signatures, 'status': state, 'missing': absent}
            np.testing.assert_array_equal(result, signed['clean'][2])
    if clean is None or abs(sum(status.values()) - 1.) > 1e-12:
        raise ValueError(f'The original response distribution changed at {key}')
    np.testing.assert_allclose(total, signed['scores'][2], atol=1e-12, rtol=0.)
    return {'key': key, 'read': row['read'], 'endpoints': row['endpoints'], 'status': status,
            'missing': missing, 'error_masks': masks, 'clean': clean}


def run(paths):
    parent = json.loads(decompress(paths.act_dev.read_bytes()))
    signed = json.loads(paths.alias_dev.read_bytes())
    inputs = {k: sha(getattr(paths, k)) for k in ('act_dev', 'alias_dev', 'capture', 'parser')}
    if (signed['stage'] != 'development' or parent['stage'] != 'development'
            or signed['source'] != sha(frozen.__file__) or signed['implementation'] != sha(guard.__file__)
            or signed['inputs'] != {'development': inputs['act_dev'], 'capture': inputs['capture'], 'parser': inputs['parser']}):
        raise ValueError('Expected the previously frozen development aliases and original branches')
    views = joblib.load(paths.capture)['frames']
    parser = joblib.load(paths.parser)['routes']
    extractor = trial.prior.VenueEvidence(parser['places'], parser['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    groups = {}
    for group, rows in parent['records'].items():
        pairs = zip(rows, signed['records'][group], strict=True)
        results = []
        for row, expected in pairs:
            if any(row[k] != expected[k] for k in ('key', 'read', 'endpoints')):
                raise ValueError('The development receipt changed')
            results.append(frame(views.pop(tuple(row['key'])), row, expected, group == 'metadata', extractor, patterns))
        groups[group] = results
        count, missing, masks = Counter(), Counter(), Counter()
        for item in results:
            count.update(item['status'])
            missing.update(item['missing'])
            masks.update(item['error_masks'])
        print(group, len(results), dict(count), 'absent', missing.most_common(), 'error masks', masks.most_common(8), flush=True)
    if views or {k: len(v) for k, v in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The matched development roster changed')
    atomic_json(paths.output, {'stage': 'development_diagnostic', 'source': sha(__file__), 'inputs': inputs, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('act_dev', 'alias_dev', 'capture', 'parser', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
