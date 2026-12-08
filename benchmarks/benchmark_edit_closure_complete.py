"""Rebuild matched one-read controls and replay all three English five-slot cohorts."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_copy_rank import other_queries, replay_query
from .benchmark_edit_closure_source_verifier import acquisition_features, make_frames, replays
from .edit_closure_copy_challenge import encode, release
from .edit_closure_copy_rank import query_features
from .edit_closure_crosswoz import ARCHIVES, load, read_split
from .edit_closure_entities import build_dialogues, canonical, public_features
from .edit_closure_multiwoz_reader import text_matrix, transcript_hash
from .edit_closure_policy_portfolio import select_portfolio
from .edit_closure_route_recovery import RouteOverlay, visible_routes
from .edit_closure_source_cohort import frame_record, read_archive, released
from .edit_closure_source_verifier import fit_verifier
from .results.edit_closure_source_verifier_20261124.route_recovery import masked_development


TESTS = ('crosswoz_test', 'dstc9_public', 'metadata_taxi')
CONTROLS = ('independent', 'ec2', 'mi', 'same_read_fixed', 'no_read', 'previous', 'analytic')
RATES = (0., .1, .25, .4)
ALIAS_BOOSTS = (.5, 2., 8.)
CODE = ('benchmark_edit_closure_complete.py', 'edit_closure_policy_portfolio.py', 'edit_closure_source_cohort.py',
        'benchmark_edit_closure_source_verifier.py', 'edit_closure_source_verifier.py', 'edit_closure_route_recovery.py',
        'edit_closure_replan.py', 'benchmark_edit_closure_replan.py', 'benchmark_edit_closure_copy_rank.py',
        'edit_closure_copy_rank.py', 'edit_closure_taxi_pairs.py', 'edit_closure_crosswoz.py', 'edit_closure_copy_challenge.py',
        'edit_closure_entities.py', 'edit_closure_open_replan.py', 'edit_closure_taxi_activity.py',
        'edit_closure_taxi_state.py', 'edit_closure_entity_belief.py', 'edit_closure_multiwoz_reader.py',
        'edit_closure_entity_context.py', 'results/edit_closure_source_verifier_20261124/route_recovery.py')


def model_paths(reader, parser, old, verifier):
    folder = Path(__file__).parent
    return {'reader_sha': sha(reader), 'parser_sha': sha(parser), 'old_sha': sha(old), 'verifier_sha': sha(verifier),
            'source_sha': {name: sha(folder/name) for name in CODE}}


def projection(raw, acts, reader, weights, cache, parser, cues=None):
    features, texts, digest = encode(raw, weights, cache, parser['weight_sha'])
    route = parser['routes']
    dialogues = build_dialogues(raw, acts, route['vocab'], route['places'])
    if cues is not None:
        dialogues = [replace(d, prefixes=tuple(replace(t, taxi_seen=t.timestamp in cues[d.key]) for t in d.prefixes))
                     for d in dialogues]
    strings, _ = text_matrix(texts, features, reader)
    matrix = sparse.hstack((strings, public_features(dialogues)), format='csr')
    return dialogues, matrix, digest


def route_support(raw, original):
    pairs = {(d['dialogue_id'], when): values for d in raw
             for when, values in visible_routes(d, original[d['dialogue_id'].split(':', 1)[1]]['messages']).items()}
    visible = {(d['dialogue_id'], int(t['turn_id'])): canonical(t['utterance']) for d in raw for t in d['turns']}
    return pairs, visible


def verified_frames(dialogues, x, parser, trace, boost):
    return make_frames(dialogues, x, parser, None if boost == 0. else RouteOverlay(*trace, boost))


def read_score(frame, field, parser, old, decoder, local=False, fixed=False):
    if decoder['gate'] is None:
        return replay_query(frame.rank, field, parser['trust'], old['ranker'], old['blend'], local=local,
                            fixed=fixed, source_penalty=decoder['source_penalty'])
    return replays(frame, field, parser, old, decoder['model'], [decoder['gate']], local=local, fixed=fixed,
                   protect_route=decoder.get('protect_route', False))[0]


def features(frame, field, parser, old, decoder, metadata):
    gate = decoder['gate']
    if gate is None:
        p = (old['ranker'], old['blend'], parser['trust'])
        data = [*query_features(frame.rank, field, *p), 0., 0., 0.]
    else:
        data = acquisition_features(frame, field, parser, old, decoder['model'], gate, decoder.get('protect_route', False))
    return [*data, float(metadata)]


def development_verifiers(original, parser, old, verifier):
    grouped = [f.case.dialogue.split(':', 1)[1] for f in original]
    found = {}
    if verifier['gate'] is not None:
        for train, held_out in GroupKFold(n_splits=5).split(original, groups=grouped):
            learned, _ = fit_verifier([original[i] for i in train], old, parser['trust'], .25)
            found.update({grouped[i]: {**verifier, 'model': learned} for i in held_out})
    return found


def calibration_decoder(frame, decoder, oof):
    if decoder['gate'] is None:
        return decoder
    return {**decoder, 'model': oof[frame.case.dialogue.split(':', 1)[1]]['model']}


def decoder_choice(original, aliases, support, parser, old, verifier, oof):
    settings = []
    safe = {'gate': None, 'source_penalty': 6.}
    decoder = {'fixed_guard': safe, 'verifier': verifier, 'literal_guard': {**verifier, 'protect_route': True}}
    strata = {'ordinary': [(0., original)], 'metadata': [(b, verified_frames(*aliases, parser, support, b))
                                                       for b in (0., *ALIAS_BOOSTS)]}
    selected = {}
    for section, variants in strata.items():
        rows = []
        for boost, frames in variants:
            for name, model in decoder.items():
                if name != 'fixed_guard' and model['gate'] is None:
                    continue
                measurements = [read_score(f, other_queries(f.rank)['ec2'], parser, old, calibration_decoder(f, model, oof))
                                for f in frames]
                n = sum(sum(s >= 0 for s in f.case.sources) for f in frames)
                score = {'stratum': section, 'boost': boost, 'decoder': name,
                         'accuracy': float(np.mean([r.exact for r in measurements])),
                         'source_accuracy': sum(r.sources for r in measurements)/n}
                rows.append(score)
                print('shared decoder validation', score, flush=True)
        previous_decoder = 'verifier' if verifier['gate'] is not None else 'fixed_guard'
        previous_boost = 8. if section == 'metadata' else 0.
        baseline = next(r for r in rows if r['decoder'] == previous_decoder and r['boost'] == previous_boost)
        admissible = [r for r in rows if r['source_accuracy'] >= baseline['source_accuracy']-1e-12]
        best = max(admissible, key=lambda r: (r['accuracy'], r['source_accuracy']))
        chosen_frames = next(frames for boost, frames in variants if boost == best['boost'])
        selected[section] = (best, decoder[best['decoder']], chosen_frames)
        settings.extend(rows)
    return selected, settings


def develop(data, weights, cache, reader, parser_path, old_path, verifier_path, bundle, output):
    parser, old, verifier = map(joblib.load, (parser_path, old_path, verifier_path))
    vectorizer = joblib.load(reader)['vectorizer']
    route = parser['routes']
    d, x, manifest, _, _ = load(data, cache/'embeddings', 'val', vectorizer, parser['weight_sha'], route['vocab'], route['places'])
    if manifest != parser['dev']:
        raise ValueError('Unexpected original validation inputs')
    raw, acts, cues, _, origins = masked_development(data)
    alt, mat, _ = projection(raw, acts, vectorizer, weights, cache/'alias-development', parser, cues)
    originals = make_frames(d, x, parser)
    oof = development_verifiers(originals, parser, old, verifier)
    chosen, tested = decoder_choice(originals, (alt, mat), route_support(raw, origins), parser, old, verifier, oof)
    x, scored, local_scores, block, groups, controls, locals_ = [], [], [], [], [], [], []
    for kind, (_, model, frames) in chosen.items():
        for frame in frames:
            local_model = calibration_decoder(frame, model, oof)
            fields = frame.case.fields
            anchors = other_queries(frame.rank)
            x.append(np.asarray([features(frame, q, parser, old, local_model, kind == 'metadata') for q in fields]))
            scored.append(np.asarray([read_score(frame, q, parser, old, local_model).exact for q in fields]))
            local_scores.append(np.asarray([read_score(frame, q, parser, old, local_model, local=True).exact for q in fields]))
            controls.append({k: fields.index(anchors[k]) for k in ('ec2', 'mi', 'analytic')})
            locals_.append({**controls[-1], 'analytic': fields.index(anchors['local_analytic'])})
            groups.append(frame.case.dialogue.split(':', 1)[1])
            block.append(kind)
    new, winner, suite, folds = select_portfolio(x, scored, controls, groups, block)
    independent, local, _, _ = select_portfolio(x, local_scores, locals_, groups, block)
    config = {name: {'boost': notes['boost'], 'decoder': model, 'notes': notes}
              for name, (notes, model, _) in chosen.items()}
    trace = model_paths(reader, parser_path, old_path, verifier_path)
    if bundle.exists() or output.exists():
        raise FileExistsError('Training requires a new path')
    joblib.dump({'select': new, 'independent': independent, 'configuration': config, **trace}, bundle)
    atomic_json(output, {'selector': winner, 'independent': local, 'all_selectors': suite, 'decoder_sweep': tested,
                         'folds': folds, 'frames': {s: len(fs) for s, (_, _, fs) in chosen.items()},
                         'bundle_sha': sha(bundle), **trace})
    print('frozen selector', winner, flush=True)


def cohort(data, past, name, parser):
    if name == 'crosswoz_test':
        raw, acts, whole = read_split(data, 'test')
        if ({d['dialogue_id'] for d in whole} & parser['seen_ids'] or
                {transcript_hash(d) for d in whole} & parser['seen_text']):
            raise ValueError('A CrossWOZ test transcript overlaps the fitting and validation sets')
        return raw, acts, None, None, {'published_dialogues': len(whole)}
    if name == 'dstc9_public':
        raw, acts, trace = release(data, past)
        return raw, acts, None, None, trace
    raw, acts, cues, _, trace = released(data, past)
    original = read_archive(data/'train.json.zip', 'train.json', ARCHIVES['train'])
    return raw, acts, cues, route_support(raw, original), trace


def compare_records(frame, original, parser, old, prior, bundle, section):
    model = bundle['configuration'][section]['decoder']
    fields = frame.case.fields
    anchor = other_queries(frame.rank)
    matrix = [features(frame, q, parser, old, model, section == 'metadata') for q in fields]
    anchors = {name: fields.index(anchor[name]) for name in ('ec2', 'mi', 'analytic')}
    main = fields[bundle['select'].choose(matrix, anchors)]
    locals_ = {**anchors, 'analytic': fields.index(anchor['local_analytic'])}
    independent = fields[bundle['independent'].choose(matrix, locals_)]
    selected = {'replan': main, 'ec2': anchor['ec2'], 'independent': independent, 'mi': anchor['mi'], 'same_read_fixed': main}
    row = frame_record(frame, parser, old, model, selected)
    earlier = frame_record(original, parser, old, prior)
    theoretical = read_score(frame, anchor['analytic'], parser, old, model)
    row['expected'].update({'previous': earlier['expected']['replan'], 'analytic': theoretical.exact})
    row['clean'].update({'previous': earlier['clean']['replan'], 'analytic': theoretical.clean})
    row['selected'].update({'previous': earlier['selected']['replan'], 'analytic': anchor['analytic']})
    row['source'].update({'previous': earlier['source']['replan'], 'analytic': theoretical.sources})
    return row


def certify(rows):
    for row in rows:
        fields = {tuple(q) for q in row['candidates']}
        if any(tuple(q) not in fields or q[1] >= row['turn'] for q in row['selected'].values()):
            raise ValueError('A method read outside its one-field historical window')
        base = row['start']['answer']
        if sum(a != b for a, b in zip(base, row['clean']['independent']['answer'], strict=True)) > 1:
            raise ValueError('Independent decoder altered multiple output slots')
        for method, answer in row['clean'].items():
            if tuple(answer['field']) != tuple(row['selected'][method]):
                raise ValueError('Readout does not match its selected field')
            aliases = {}
            for atom, value in zip(answer['plan'], answer['answer'], strict=True):
                if isinstance(atom, tuple):
                    if atom[1] >= row['turn'] or aliases.setdefault(atom, value) != value:
                        raise ValueError('A closed historical binding was violated')
                elif (atom or '') != value:
                    raise ValueError('A literal changed during materialization')


def one_rate(row, method, rate):
    expected = row['expected'][method]
    clean = row['start']['answer'] if method == 'no_read' else None
    exact = (all(v in targets for v, targets in zip(clean, row['reference'], strict=True)) if clean is not None
             else row['clean'][method]['correct'])
    uniform = (expected-.75*int(exact))/.25
    return (1.-rate)*int(exact)+rate*uniform


def comparison(blocks, rate):
    methods = ('replan', *CONTROLS)
    clustered = []
    for rows in blocks:
        groups = {}
        for row in rows:
            part = groups.setdefault(row['dialogue'], np.zeros(1+len(methods)))
            part[0] += 1
            part[1:] += [one_rate(row, method, rate) for method in methods]
        clustered.append(np.array([groups[k] for k in sorted(groups)]))
    total = sum(a.sum(axis=0) for a in clustered)
    rng = np.random.default_rng(48393)
    samples = np.concatenate([sum(a[rng.integers(len(a), size=(100, len(a)))].sum(axis=1) for a in clustered) for _ in range(160)])
    intervals = {}
    for i, c in enumerate(CONTROLS, 2):
        difference = (samples[:, 1]-samples[:, i])/samples[:, 0]
        intervals[c] = {'delta': float((total[1]-total[i])/total[0]), 'ci95': np.quantile(difference, [.025, .975]).tolist(),
                        'family_ci95': np.quantile(difference, [.025/len(CONTROLS), 1.-.025/len(CONTROLS)]).tolist()}
    return {'frames': int(total[0]), 'dialogues': sum(len(a) for a in clustered),
            'accuracy': dict(zip(methods, (total[1:]/total[0]).tolist(), strict=True)), 'contrasts': intervals}


def source_scores(rows):
    names = ('replan', *CONTROLS)
    count = sum(r['source_labels'] for r in rows)
    if count == 0:
        raise ValueError('Source diagnostics require labeled endpoints')
    return {'endpoints': count, 'accuracy': {m: sum(r['source'][m] for r in rows)/count for m in names}}


def confirm(data, past, weights, cache, reader, parser_path, old_path, verifier_path, bundle, development, output):
    model, parser, old, prior = map(joblib.load, (bundle, parser_path, old_path, verifier_path))
    trace = model_paths(reader, parser_path, old_path, verifier_path)
    if any(model[k] != v for k, v in trace.items()) or json.loads(development.read_bytes())['bundle_sha'] != sha(bundle):
        raise ValueError('The held-out replay does not match the frozen code and configuration')
    vectorizer = joblib.load(reader)['vectorizer']
    results, rows_by_test = {}, {}
    for name in TESTS:
        raw, acts, cues, support, provenance = cohort(data, past, name, parser)
        d, x, text_sha = projection(raw, acts, vectorizer, weights, cache/name, parser, cues)
        kind = 'metadata' if cues is not None else 'ordinary'
        candidate = verified_frames(d, x, parser, support, model['configuration'][kind]['boost'])
        previous = verified_frames(d, x, parser, support, 8. if cues is not None else 0.)
        if [(f.case.dialogue, f.case.turn) for f in candidate] != [(f.case.dialogue, f.case.turn) for f in previous]:
            raise ValueError('Unmatched held-out candidate records')
        rows = [compare_records(f, old_f, parser, old, prior, model, kind) for f, old_f in zip(candidate, previous, strict=True)]
        certify(rows)
        stats = {str(rate): comparison([rows], rate) for rate in RATES}
        source = source_scores(rows)
        print(name, stats['0.25']['accuracy'], 'strict source', source, flush=True)
        rows_by_test[name] = rows
        results[name] = {'provenance': provenance, 'text_sha': text_sha, 'rates': stats, 'source_accuracy': source}
    pooled = {str(rate): comparison(list(rows_by_test.values()), rate) for rate in RATES}
    print('all three cohorts', pooled['0.25'], flush=True)
    atomic_json(output, {'bundle_sha': sha(bundle), 'weight_sha': parser['weight_sha'], 'pooled': pooled,
                         'source_accuracy': source_scores([r for rows in rows_by_test.values() for r in rows]),
                         'test_results': results, 'records': rows_by_test, **trace})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop', 'confirm'))
    names = ('data', 'weights', 'cache', 'reader', 'parser', 'old', 'verifier', 'bundle', 'output')
    for name in names:
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--past', type=Path)
    cli.add_argument('--development', type=Path)
    args = cli.parse_args()
    values = tuple(getattr(args, name) for name in names)
    if args.stage == 'develop':
        develop(*values)
    else:
        if args.past is None or args.development is None:
            cli.error('Confirmation requires the old dataset root and the frozen development record')
        confirm(values[0], args.past, *values[1:-1], args.development, values[-1])
