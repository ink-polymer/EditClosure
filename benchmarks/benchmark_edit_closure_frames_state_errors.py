"""Training-fold decomposition of the complete-state errors at the frozen address."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import joblib

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_frames_discourse as previous
from . import benchmark_edit_closure_frames_state_menu as state_menu
from . import edit_closure_frames_repair as repair


base = previous.base
FROZEN = previous.UPSTREAM.parent / 'edit_closure_frames_discourse_20261206'


def load_model():
    lock = base.prev.read_json(FROZEN / 'development-freeze.json')
    artifact = FROZEN / 'development-heads.joblib'
    if (sha(artifact) != lock['heads'] or sha(previous.__file__) != lock['runner']
            or sha(previous.discourse.__file__) != lock['implementation']):
        raise ValueError('The baseline has changed since the last experiment')
    ranker, policies = joblib.load(artifact)
    heads, config = base.load(previous.UPSTREAM)
    calibration, matched = policies['context']
    routed = previous.discourse.RoutedModel(heads[4])
    probe = replace(heads[4], model=routed, vectorizer=routed, report_gate=routed)
    return heads, config, ranker, calibration, (matched, *heads[1:4], probe, heads[5])


def public_history(turns, index, lexicon):
    values = defaultdict(set)
    for earlier in turns[:index]:
        for act in base.prev.native.acts(earlier):
            args = base.prev.native.arguments([act], writes_only=False)
            for s, tokens in repair.normalize(args, lexicon.alias).items():
                values[s].add(tokens)
    return values


def run_fold(corpus, vectors, keys, model):
    heads, config, ranker, calibration, revised = model
    counts, missing, wrong, single, unseen = (Counter() for _ in range(5))
    examples = []
    cases = base.prev.confidence.run_cases(corpus, vectors, keys, heads[0])
    items = previous.prepare(cases, corpus, heads)
    vocab = heads[0][-1]
    for (pub, past, turn), q, prepared, _, _ in previous.plans(items, heads, config, ranker, calibration, 'context'):
        compiled = base.engine.compile_one(pub, revised[0], revised[1], revised[3], revised[4],
                                           revised[5], config['read_floor'], trip=False, prepared=prepared, address=q)
        clean = base.prev.native.read_log(past, q)
        predicted, _ = state_menu.state_response(pub, q, clean, compiled, revised)
        output = {s: a.value for s, a in predicted.items() if a.value}
        truth, _ = base.prev.native.target(turn, pub)
        pool = base.engine.models.slot_pool(base.engine.models.prior_options(pub, vocab), q, clean)
        # union in the start: locking a previously held value is feasible, even
        # if the post-read candidate construction no longer lists its binding.
        locked = prepared[2][True][0]
        fixed = {s: base.engine.models.materialize(s, a, q, clean) for s, a in locked.items()}
        allowed = {s: {a.value for a in opts} for s, opts in pool.items()}
        for s, a in fixed.items():
            allowed.setdefault(s, set()).add(a.value)
        errors = sorted(s for s in output.keys() | truth.keys() if output.get(s) != truth.get(s))
        absent = [s for s in truth if truth[s] not in allowed.get(s, ())]
        hist = public_history(corpus[pub.key[0]]['turns'], pub.key[1], heads[0][0])
        for s, vals in pub.mentions.items():
            hist[s].add(vals)
        counts['frames'] += 1
        counts['actual_correct'] += not errors
        counts['slotwise_menu_covers_target'] += not absent
        if errors:
            counts['incorrect_but_covered'] += not absent
            counts['incorrect_missing_value'] += bool(absent)
        else:
            assert not absent
        # Upper bound for a candidate extension restricted to earlier visible
        # same-slot values; auditing atoms separately exposes missing unions.
        counts['menu_plus_past_mentions'] += all(truth[s] in hist[s] for s in absent)
        counts['menu_plus_past_atoms'] += all(set(truth[s]) <= {v for vs in hist[s] | allowed.get(s, set())
                                                              for v in vs} for s in absent)
        missing.update(absent)
        wrong.update(errors)
        if len(errors) == 1:
            single.update(errors)
        for s in absent:
            unseen[s, str(truth[s])] += 1
        if absent and len(examples) < 15:
            examples.append({'key': pub.key, 'missing': absent, 'incorrect': errors})
    assert counts['actual_correct'] + counts['incorrect_but_covered'] + counts['incorrect_missing_value'] == len(keys)
    return {**counts, 'missing_by_field': dict(missing.most_common()), 'wrong_by_field': dict(wrong.most_common()),
            'only_wrong_field': dict(single.most_common()),
            'most_frequent_missing_values': [[s, v, n] for (s, v), n in unseen.most_common(25)],
            'examples': examples}


def arguments():
    parser = ArgumentParser(description=__doc__)
    for name in ('archive', 'weights', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments()
    corpus, vectors, split, parent = base.prev.inputs(args)
    assert not set(corpus) & set(parent['split_dialogues']['test'])
    model = load_model()
    for fold in ('rank_fit', 'gate_fit', 'select'):
        result = run_fold(corpus, vectors, split['roster'][fold], model)
        atomic_json(args.output / (fold + '-state-errors.json'), result)
        print(fold, {k: v for k, v in result.items() if isinstance(v, int)}, flush=True)


if __name__ == '__main__':
    main()
