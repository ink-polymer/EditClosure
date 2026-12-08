"""Fit matched one-read heads and diagnose closure on the original development data."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_complete as complete
from . import benchmark_edit_closure_spokenwoz as paper
from . import edit_closure_trippy as trippy
from .edit_closure_copy_challenge import encode
from .edit_closure_crosswoz import cached
from .edit_closure_multiwoz_reader import raw_text, text_bundle
from .results.edit_closure_directed_endpoints_20261124.verify import intervals


ARMS = ('independent', 'fixed_plan', 'closed_replan', 'trippy_mpnet', 'typed_peer')
COMPARISONS = (('closed_replan', 'independent'), ('closed_replan', 'fixed_plan'),
               ('closed_replan', 'trippy_mpnet'), ('typed_peer', 'trippy_mpnet'))
FAMILY = 150 + len(COMPARISONS)*3*2


@dataclass(frozen=True)
class Example:
    frame: object
    original: object
    spans: tuple
    legal: tuple
    turn: object
    embedding: np.ndarray
    sources: tuple


@dataclass(frozen=True)
class Memory:
    plan: tuple
    answer: tuple


def examples(paths, fitted, partition):
    parser, old, _, frozen, reader, span_model, correction, opened, guard, venues = fitted
    extractor = join.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    for _, section, raw, frames in join.old.partitions(paths, partition, parser, frozen, reader['vectorizer']):
        dialogues = {d['dialogue_id']: d for d in raw}
        if section == 'metadata':
            dense, _, _ = encode(raw, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
        else:
            texts, digest = text_bundle(raw)
            dense, _ = cached(paths.features/'embeddings', partition, texts, digest, parser['weight_sha'])
        embeddings = {(d, t): value for (d, t, _, _), value in zip(raw_text(raw), dense, strict=True)}
        metadata = section == 'metadata'
        decoder = frozen['configuration'][section]['decoder']
        for f in frames:
            case = f.case
            key = case.dialogue, case.turn
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            spans = join.predict_spans(span_model, prefix)
            typed = join.score(extractor, venues['models'], prefix)
            hints = join.field_text_hints(prefix, case.fields, spans)
            controls = {m: case.fields.index(q) for m, q in join.other_queries(f.rank).items()}
            public = [complete.features(f, q, parser, old, decoder, metadata) for q in case.fields]
            selected = frozen['select'].choose(public, controls)
            field = case.fields[selected]
            if field[1] >= case.turn:
                raise ValueError(f'Invalid historical read for {key}')
            matrix = np.column_stack((join.query_features(f, case.fields, spans, hints, metadata), public,
                                      frozen['select'].scores(public)))
            update = join.OpenUpdate(join.StateCorrection(f, field, parser, old, decoder, join.SUPPORT, metadata),
                                     correction, spans, hints)
            result = join.record(f, update, opened, guard, field, matrix[selected], typed, spans, section)
            yield Example(result, case.worlds[f.rank.start], spans, case.fields, f.rank.turn, embeddings[key], case.sources)
        print(partition, section, len(frames), 'frames prepared', flush=True)


def options(example, row, slot, common_start=False):
    first = example.original
    open_slots = ()
    if common_start:
        plans, answers = zip(*(pool[0] for pool in row.pools), strict=True)
        first = Memory(plans, answers)
        open_slots = tuple(i for i, (a, v) in enumerate(zip(plans, answers, strict=True)) if a == row.field and v == row.response)
    heads, matrix = trippy.options(example.turn, first, example.spans, example.legal, row.field, row.response, slot, open_slots)
    return heads, matrix, trippy.gate_features(matrix, example.embedding)


def value_mass(row, targets):
    return join.RATE*len(set(row.alternatives) & set(targets))/row.alphabet + (1.-join.RATE)*int(row.clean in targets)


def gate_training(examples, common_start):
    for example in examples:
        for row in example.frame.scenarios:
            for slot, targets in enumerate(row.reference):
                heads, matrix, gate = options(example, row, slot, common_start)
                label = example.sources[slot-3] if slot >= 3 else -1
                exact = [value_mass(row, targets)/row.weight if p.observed else int(p.value in targets) for p in heads]
                source = [int(label >= 0 and p.source == label) for p in heads]
                # If multiple routes have the same supervision, use the declared gate order.
                best = max(range(len(heads)), key=lambda i: (exact[i], source[i], -trippy.MODES.index(heads[i].mode)))
                order = heads[best].mode if exact[best] > 0. else None
                correctness = [(v if label < 0 else v*(.5+.5*s)) for v, s in zip(exact, source, strict=True)]
                yield slot, heads, matrix, gate, correctness, order, row.weight


def combine(pools, forecast):
    """Only the permitted binding decisions differ across the three decoder arms."""
    independent = tuple(int(scores.argmax()) for scores in forecast)
    locked = [np.where([atom == p[0][0] for atom, _ in p], scores, -np.inf)
              for p, scores in zip(pools, forecast, strict=True)]
    fixed, _ = join.preferred(pools, locked, False)
    replanned, _ = join.preferred(pools, forecast, False)
    return dict(zip(ARMS[:3], (independent, tuple(fixed), tuple(replanned)), strict=True))


def metrics(row, output, sources):
    """Integrate the original noise channel, including open copies in a response class."""
    observed = [r for p, r in zip(output, row.reference, strict=True) if p.observed]
    targets = set.intersection(*(set(r) for r in observed)) if observed else None
    possible = all(p.observed or p.value in r for p, r in zip(output, row.reference, strict=True))
    mass = (row.weight if targets is None else value_mass(row, targets)) if possible else 0.
    copies = sum(s >= 0 and s == p.source for s, p in zip(sources, output[3:], strict=True))
    clean = (int(possible and (targets is None or row.clean in targets)), copies) if row.clean is not None else None
    return np.array([mass, row.weight*copies]), clean


def evaluate(example, heads, typed, common_start):
    value, source, gate, pointer = heads
    totals = {m: np.zeros(2) for m in ARMS[:-1]}
    clean, gate_counts, violations = {}, {}, dict.fromkeys(ARMS[:-1], 0)
    scenarios = example.frame.scenarios
    if not scenarios or any(list(s.field) != typed['read'] for s in scenarios):
        raise ValueError(f'The paper arm used a different address at {example.frame.key}')
    if not np.isclose(sum(r.weight for r in scenarios), 1., atol=1e-12, rtol=0.):
        raise ValueError('The readout response law does not sum to one')
    for row in scenarios:
        x = np.concatenate(row.features)
        combined = np.log(np.clip(value.predict(x), .01, .99))+.2*np.clip(source.predict(x), 0., 1.)*x[:, 6]
        scores = np.split(combined, np.cumsum([len(p) for p in row.pools])[:-1])
        selections = {method: tuple(trippy.Option('binding', atom, name, atom == row.field and name == row.response)
                                    for atom, name in (p[i] for p, i in zip(row.pools, ids, strict=True)))
                      for method, ids in combine(row.pools, scores).items()}
        option_rows = [options(example, row, i, common_start) for i in range(5)]
        logits = gate.predict_log_proba([g for _, _, g in option_rows])
        out = []
        for (candidates, features, _), log_scores in zip(option_rows, logits, strict=True):
            chosen = trippy.choose(candidates, pointer.predict(features), dict(zip(gate.classes_, log_scores)), gate.classes_)
            out.append(chosen)
            gate_counts[chosen.mode] = gate_counts.get(chosen.mode, 0.) + row.weight
        selections['trippy_mpnet'] = tuple(out)
        for method, selection in selections.items():
            binding = {}
            conflict = False
            for choice in selection:
                if isinstance(choice.atom, tuple):
                    if choice.atom[1] >= example.frame.key[1]:
                        raise ValueError('A decoder used a future address')
                    payload = None if choice.observed else choice.value
                    conflict |= binding.setdefault(choice.atom, payload) != payload
            if method in ('fixed_plan', 'closed_replan') and conflict:
                raise ValueError('The shared decode returned an inconsistent binding')
            violations[method] += row.weight*conflict
            weighted, factual = metrics(row, selection, example.sources)
            totals[method] += weighted
            if factual is not None:
                if method in clean:
                    raise ValueError('Multiple clean responses for the same method')
                clean[method] = factual
    if clean.keys() != totals.keys():
        raise ValueError('The factual response was omitted')
    return {'key': example.frame.key, 'read': scenarios[0].field, 'endpoints': example.frame.endpoints,
            'expected': {**{m: v.tolist() for m, v in totals.items()}, 'typed_peer': typed['scores'][-1]},
            'clean': {**clean, 'typed_peer': typed['clean'][-1]}, 'violations': violations, 'trippy_gate_mass': gate_counts}


def summarize(groups):
    out = {}
    for name, rows in groups.items():
        scores = {m: np.asarray([r['expected'][m] for r in rows]) for m in ARMS}
        deltas = np.stack([scores[m]-scores[b] for m, b in COMPARISONS], axis=1)
        deltas[np.abs(deltas) < 1e-12] = 0.
        denom = [len(rows), sum(r['endpoints'] for r in rows)]
        bounds = intervals(rows, deltas, FAMILY)
        contrast = {f'{m}/{b}': v.T.tolist() for (m, b), v in zip(COMPARISONS, bounds.transpose(1, 0, 2), strict=True)}
        out[name] = {'frames': denom[0], 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': denom[1],
                     'scores_percent': {m: (100*p.sum(axis=0)/denom).tolist() for m, p in scores.items()},
                     'contrast_pp': contrast}
        print(name, out[name], flush=True)
    return out


def run(paths):
    paths.artifact = paper.BASE/'edit_closure_complete_20261124'
    for name, path in paper.ARTIFACTS.items():
        setattr(paths, name, paper.BASE/path)
    values = ('reader', 'spans', 'prior', 'open_model', 'guard', 'venues')
    paths.output.mkdir()
    fitted = (*join.expanded.models(paths.artifact), *(joblib.load(getattr(paths, k)) for k in values))
    parser, _, _, frozen, _, _, _, opened, guard, _ = fitted
    if (opened['integrity'] != join.expanded.integrity(paths)
            or guard['integrity']['inputs'] != join.old.acceptance.identity(paths)):
        raise ValueError('The original candidate or frozen reader changed')
    training = list(examples(paths, fitted, 'train'))
    if len(training) != 1834 or len({e.frame.key for e in training}) != len(training):
        raise ValueError('The original fitting roster changed')
    value, source = join.fit([(e.frame, e.sources) for e in training])
    gate, pointer, labelled, class_mass = trippy.fit(gate_training(training, paths.common_start))
    frozen_path = paths.output/'heads.joblib'
    joblib.dump((value, source, gate, pointer), frozen_path)
    dev_path = paper.BASE/'edit_closure_postread_source_20261125/route-development.json'
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'stage': 'development_only', 'source': sha(__file__), 'trippy': sha(trippy.__file__),
                         'mpnet': parser['weight_sha'], 'heads': sha(frozen_path), 'read_budget': 1, 'rate': join.RATE,
                         'inputs': {k: sha(getattr(paths, k)) for k in values}, 'frozen_selector': sha(paths.artifact/'frozen.joblib'),
                         'training_frames': len(training), 'training_dialogues': len({e.frame.key[0] for e in training}),
                         'gate_supervised_rows': labelled, 'gate_training_mass': class_mass, 'common_start': paths.common_start,
                         'family': FAMILY, 'development_archive': sha(dev_path)})
    reference = json.loads(dev_path.read_bytes())
    if reference['methods'][-1] != paper.PRIMARY:
        raise ValueError('Expected the development-frozen paper version')
    books = {section: {tuple(r['key']): r for r in rows} for section, rows in reference['records'].items()}
    groups = {k: [] for k in books}
    train_keys = {e.frame.key[0].split(':', 1)[1] for e in training}
    del training
    for e in examples(paths, fitted, 'val'):
        if e.frame.key[0].split(':', 1)[1] in train_keys:
            raise ValueError('Training origin appears in development')
        peer = books[e.frame.section].pop(e.frame.key)
        if peer['endpoints'] != e.frame.endpoints:
            raise ValueError('The development annotation support differs')
        groups[e.frame.section].append(evaluate(e, (value, source, gate, pointer), peer, paths.common_start))
    if any(books.values()) or {k: len(v) for k, v in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original development roster changed')
    atomic_json(paths.output/'development.json', {'freeze': sha(freeze), 'stage': 'development_diagnostic',
                'summary': summarize(groups), 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--common-start', action='store_true', help='Give TripPy the shared read-conditioned initialization')
    run(cli.parse_args())
