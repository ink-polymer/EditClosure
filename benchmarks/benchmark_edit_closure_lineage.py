"""Calibrate one-read EditClosure with explicit, value-preserving COPY lineage."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_complete as complete
from .benchmark_edit_closure_copy_rank import other_queries
from .benchmark_edit_closure_source_verifier import make_frames
from .edit_closure_crosswoz import load
from .edit_closure_policy_portfolio import Portfolio, relative_features, select_portfolio, switch, train_components
from .edit_closure_read_decision import ReadDecision
from .results.edit_closure_source_verifier_20261124.route_recovery import masked_development


SUPPORT = .65
DECODERS = ('keep', 'recover', 'mass')
MEASURES = ('ec2', 'mi', 'analytic')
FIELD_ORDER = (*MEASURES, 'forecast')


def trace(artifact, previous):
    inputs = ('parser.joblib', 'old.joblib', 'verifier.joblib', 'frozen.joblib', 'development.json')
    actual = complete.model_paths(previous, artifact/inputs[0], artifact/inputs[1], artifact/inputs[2])
    frozen = json.loads((artifact/'development.json').read_bytes())
    if any(frozen[key] != value for key, value in actual.items()) or frozen['bundle_sha'] != sha(artifact/'frozen.joblib'):
        raise ValueError('The lineage experiment requires the frozen matched prior pipeline')
    sources = ('benchmark_edit_closure_lineage.py', 'edit_closure_lineage.py', 'edit_closure_read_decision.py')
    return {'base': {key: sha(artifact/key) for key in inputs}, 'reader': sha(previous),
            'implementation': {key: sha(Path(__file__).with_name(key)) for key in sources}}


def query_inputs(frame, parser, old, decoder, mode):
    fields = frame.case.fields
    decisions = [ReadDecision(frame, q, parser, old, decoder) for q in fields]
    forecast = [d.inspect() for d in decisions]
    x = np.asarray([[*complete.features(frame, q, parser, old, decoder, False)[:-1], *f]
                    for q, f in zip(fields, forecast, strict=True)])
    anchors = other_queries(frame.rank)
    indices = {m: fields.index(anchors[m]) for m in MEASURES}
    indices['forecast'] = int(np.argmax(np.asarray(forecast)[:, DECODERS.index(mode)]))
    return decisions, x, indices


def calibrate(features, exact, source, labels, choices, groups, strata, prior_source):
    """Cross-fit a decision rule, with source non-degradation checked on its own choices."""
    families = ('ridge', 'trees', 'mixed')
    weights = (0., .2, .5)
    margins = (0., .025, .075)
    settings = [(w, family, fallback, margin) for w in weights for family in families
                for fallback in FIELD_ORDER for margin in margins]
    observed = np.empty((len(settings)+len(FIELD_ORDER), len(features)), dtype=int)
    folds = list(GroupKFold(n_splits=5).split(features, groups=groups))
    for fit, validate in folds:
        for w in weights:
            reward = [a + w*b/2 for a, b in zip(exact, source, strict=True)]
            scale, ridge, trees = train_components(features, reward, fit)
            for i in validate:
                x = relative_features(features[i])/scale
                line, tree = ridge.predict(x), trees.predict(x)
                predictions = {'ridge': line, 'trees': tree, 'mixed': (line+tree)/2}
                for k, (w_, family, fallback, margin) in enumerate(settings):
                    if w_ == w:
                        observed[k, i] = switch(predictions[family], choices[i][fallback], margin)
    for j, method in enumerate(FIELD_ORDER, len(settings)):
        observed[j] = [row[method] for row in choices]
    controls = {m: np.asarray([e[c[m]] for e, c in zip(exact, choices, strict=True)]) for m in MEASURES}
    sections = {s: np.flatnonzero(np.asarray(strata) == s) for s in set(strata)}
    metrics = []
    for index, selected in enumerate(observed):
        utility = np.asarray([exact[i][j] for i, j in enumerate(selected)])
        retrieved = np.asarray([source[i][j] for i, j in enumerate(selected)])
        accuracy = {s: float(utility[ids].mean()) for s, ids in sections.items()}
        improvements = {s: {m: float((utility[ids]-b[ids]).mean()) for m, b in controls.items()}
                        for s, ids in sections.items()}
        src = {s: float(retrieved[ids].sum()/sum(labels[i] for i in ids)) for s, ids in sections.items()}
        gains = [d for row in improvements.values() for d in row.values()]
        safe = all(src[s] >= prior_source[s]-1e-12 for s in sections)
        metrics.append({'index': index, 'config': settings[index] if index < len(settings) else FIELD_ORDER[index-len(settings)],
                        'exact': accuracy, 'improvements': improvements, 'source': src, 'source_gate': safe,
                        'minimum_gain': min(gains), 'mean_gain': float(np.mean(gains)),
                        'source_margin': min(src[s]-prior_source[s] for s in sections)})
    chosen = max(metrics, key=lambda r: (r['source_gate'], r['minimum_gain'], r['mean_gain'], r['source_margin']))
    if isinstance(chosen['config'], str):
        return chosen['config'], chosen, metrics
    w, family, fallback, margin = chosen['config']
    reward = [a + w*b/2 for a, b in zip(exact, source, strict=True)]
    suite = train_components(features, reward, range(len(reward)))
    return Portfolio(*suite, family, fallback, margin), chosen, metrics


def develop(data, weights, cache, reader, artifact, model, output, sources):
    parser, old, prior, previous = (joblib.load(artifact/f'{name}.joblib')
                                    for name in ('parser', 'old', 'verifier', 'frozen'))
    vectorizer = joblib.load(reader)['vectorizer']
    routes = parser['routes']
    dialogues, x, original, _, _ = load(data, cache/'embeddings', 'val', vectorizer, parser['weight_sha'],
                                        routes['vocab'], routes['places'])
    if original != parser['dev']:
        raise ValueError('Unrecognized validation set')
    regular = make_frames(dialogues, x, parser)
    oof = complete.development_verifiers(regular, parser, old, prior)
    raw, acts, cues, _, originals = masked_development(data)
    alias, matrix, _ = complete.projection(raw, acts, vectorizer, weights, cache/'alias-development', parser, cues)
    alias_support = complete.route_support(raw, originals)
    features, targets, origins, labels, choices, groups, strata = [], [], [], [], [], [], []
    local_targets, local_choices = [], []
    source_floor, used, summaries = {}, {}, {}
    for section in ('ordinary', 'metadata'):
        config = previous['configuration'][section]
        frames = regular if section == 'ordinary' else complete.verified_frames(alias, matrix, parser, alias_support, config['boost'])
        exact, lineage = {m: [] for m in DECODERS}, {m: [] for m in DECODERS}
        counts, history = [], []
        for frame in frames:
            decoder = complete.calibration_decoder(frame, config['decoder'], oof)
            original = complete.calibration_decoder(frame, prior, oof)
            alternatives = other_queries(frame.rank)
            baseline = complete.read_score(frame, alternatives['ec2'], parser, old, original)
            counts.append(sum(s >= 0 for s in frame.case.sources))
            history.append(baseline.sources)
            single = ReadDecision(frame, alternatives['ec2'], parser, old, decoder)
            for mode in DECODERS:
                row = single.replay(mode, SUPPORT)
                exact[mode].append(row.exact)
                lineage[mode].append(row.sources)
        source_floor[section] = sum(history)/sum(counts)
        summary = {m: {'exact': float(np.mean(exact[m])), 'source': sum(lineage[m])/sum(counts)} for m in DECODERS}
        for m in DECODERS:
            print(section, m, summary[m], flush=True)
        safe = [m for m in DECODERS if summary[m]['source'] >= source_floor[section]-1e-12]
        mode = max(safe, key=lambda m: summary[m]['exact']) if safe else max(DECODERS, key=lambda m: summary[m]['source'])
        used[section] = mode
        summaries[section] = summary
        for frame, count in zip(frames, counts, strict=True):
            decoder = complete.calibration_decoder(frame, config['decoder'], oof)
            decisions, x, alternatives = query_inputs(frame, parser, old, decoder, mode)
            measured = [d.replay(mode, SUPPORT) for d in decisions]
            features.append(x)
            targets.append(np.asarray([r.exact for r in measured]))
            local_targets.append(np.asarray([d.replay(mode, SUPPORT, local=True).exact for d in decisions]))
            local_choices.append({**alternatives,
                                  'analytic': frame.case.fields.index(other_queries(frame.rank)['local_analytic'])})
            origins.append(np.asarray([r.sources for r in measured]))
            labels.append(count)
            choices.append(alternatives)
            groups.append(frame.case.dialogue.split(':', 1)[1])
            strata.append(section)
        print('development rows', section, len(frames), 'prior source floor', source_floor[section], 'selected', mode, flush=True)
    policy, selected, tried = calibrate(features, targets, origins, labels, choices, groups, strata, source_floor)
    independent, local, _, _ = select_portfolio(features, local_targets, local_choices, groups, strata)
    print('frozen policy', selected, flush=True)
    joblib.dump({'policy': policy, 'independent': independent, 'modes': used, 'integrity': sources}, model)
    atomic_json(output, {'decoder': used, 'decoder_scores': summaries, 'source_floor': source_floor,
                         'policy': selected, 'policies': tried, 'independent': local, 'model': sha(model), **sources})


def attach_read(row, field, read):
    row['selected'][field] = read.clean['field']
    for name, value in zip(('expected', 'source', 'repaired_source', 'source_and_state', 'changed', 'sampled', 'clean'),
                           (read.exact, read.sources, read.source_repairs, read.joint_repairs, read.changed, read.sampled, read.clean),
                           strict=True):
        row[name][field] = value


def confirm(data, past, weights, cache, reader, artifact, model, development, output, sources):
    fitted = joblib.load(model)
    if fitted['integrity'] != sources or sha(model) != json.loads(development.read_bytes())['model']:
        raise ValueError('The policy or its inputs changed after calibration')
    parser, old, prior, previous = (joblib.load(artifact/f'{name}.joblib') for name in ('parser', 'old', 'verifier', 'frozen'))
    vectorizer = joblib.load(reader)['vectorizer']
    results, records, ceilings = {}, {}, {}
    for cohort in complete.TESTS:
        raw, acts, cues, support, provenance = complete.cohort(data, past, cohort, parser)
        dialogue, x, digest = complete.projection(raw, acts, vectorizer, weights, cache/cohort, parser, cues)
        kind = 'metadata' if cues is not None else 'ordinary'
        config = previous['configuration'][kind]
        working = complete.verified_frames(dialogue, x, parser, support, config['boost'])
        basis = complete.verified_frames(dialogue, x, parser, support, 8. if cues is not None else 0.)
        mode, policy = fitted['modes'][kind], fitted['policy']
        decoder = config['decoder']
        rows = []
        achievable = []
        for frame, baseline in zip(working, basis, strict=True):
            if (frame.case.dialogue, frame.case.turn) != (baseline.case.dialogue, baseline.case.turn):
                raise ValueError('Incompatible prior and candidate cohorts')
            old_row = complete.compare_records(frame, baseline, parser, old, prior, previous, kind)
            decisions, features, choices = query_inputs(frame, parser, old, decoder, mode)
            winner = choices[policy] if isinstance(policy, str) else policy.choose(features, choices)
            tests = [d.replay(mode, SUPPORT) for d in decisions]
            row = old_row
            for key in ('expected', 'source', 'clean', 'selected'):
                row[key]['previous_complete'] = row[key]['replan']
            for name, index in {'replan': winner, **{m: choices[m] for m in MEASURES}}.items():
                attach_read(row, name, tests[index])
            attach_read(row, 'same_read_fixed', decisions[winner].replay(mode, SUPPORT, fixed=True))
            local_choices = {**choices, 'analytic': frame.case.fields.index(other_queries(frame.rank)['local_analytic'])}
            independent = fitted['independent'].choose(features, local_choices)
            attach_read(row, 'independent', decisions[independent].replay(mode, SUPPORT, local=True))
            achievable.append(max(d.exact for d in tests))
            rows.append(row)
        complete.certify(rows)
        ceilings[cohort] = float(np.mean(achievable))
        results[cohort] = {'text_sha': digest, 'provenance': provenance,
                           'rates': {str(rate): complete.comparison([rows], rate) for rate in complete.RATES},
                           'source_accuracy': complete.source_scores(rows),
                           'previous_complete': {'exact': float(np.mean([r['expected']['previous_complete'] for r in rows])),
                                                 'source': sum(r['source']['previous_complete'] for r in rows)/sum(r['source_labels'] for r in rows)}}
        print(cohort, results[cohort]['rates']['0.25']['accuracy'], results[cohort]['source_accuracy'],
              'previous complete', results[cohort]['previous_complete'], 'choice oracle', ceilings[cohort], flush=True)
        records[cohort] = rows
    all_rows = [row for rows in records.values() for row in rows]
    pooled = {str(rate): complete.comparison(list(records.values()), rate) for rate in complete.RATES}
    atomic_json(output, {'model': sha(model), **sources, 'test_results': results, 'pooled': pooled, 'ceiling': ceilings,
                         'source': complete.source_scores(all_rows), 'records': records})
    print('pooled', pooled['0.25'], 'COPY sources', complete.source_scores(all_rows), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop', 'confirm'))
    shared = ('data', 'weights', 'cache', 'reader', 'artifact', 'model', 'output')
    for name in shared:
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--past', type=Path)
    cli.add_argument('--development', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.stage == 'develop' and args.model.exists():
        cli.error('Use new output paths')
    integrity = trace(args.artifact, args.reader)
    if args.stage == 'develop':
        develop(*(getattr(args, name) for name in shared), integrity)
    else:
        if args.past is None or args.development is None:
            cli.error('Confirmation requires the prior data root and frozen development report')
        confirm(args.data, args.past, *(getattr(args, name) for name in shared[1:-1]), args.development, args.output, integrity)
