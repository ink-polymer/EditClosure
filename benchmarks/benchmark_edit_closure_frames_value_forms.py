"""Paired training-fold experiment with identical addresses and a shared public lexicalizer."""

from dataclasses import replace
import gzip
import json
import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_state_errors as setup
from . import edit_closure_frames_value_forms as forms


previous, base = setup.previous, setup.base
FAMILY = previous.FAMILY + 64


def transform(items, corpus, model, lexicon):
    heads, config, ranker, calibration, _ = model
    for (pub, past, turn), q, prep, active, witnesses in previous.plans(
            items, heads, config, ranker, calibration, 'context'):
        new = lexicon.public(pub)
        if (pub.bank == new.bank and pub.current == new.current and pub.recent == new.recent
                and pub.mentions == new.mentions and pub.links == new.links):
            yield (pub, past, turn), q, prep, active, witnesses
            continue
        # The address has been committed. Recompute both methods' shared
        # starting state and pending evidence using only the new public view.
        new_item, = previous.prepare([(new, past, turn)], corpus, heads)
        candidates = [w for w in previous.candidates(new_item, ranker, 'context') if (w.frame, w.slot) == q]
        _, updated, active = previous.discourse.plan(new, new_item[1], heads[4], config['read_floor'],
                                                     candidates, calibration)
        yield (new, past, turn), q, updated, active, candidates


def pairs(folder, name):
    return json.loads(gzip.decompress((folder / name).read_bytes()))


def compare(rows, older):
    scorer = base.prev.prior.scorer
    for r, o in zip(rows, older, strict=True):
        assert list(r['key']) == o['key'] and list(r['address']) == o['address'] and r['copy_labels'] == o['copy_labels']
    new, old = scorer.points(rows), scorer.points(older)
    clusters = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in rows]
    stats = {}
    for index, method in enumerate(scorer.models.METHODS):
        v = np.stack([new[:, index], old[:, index]], axis=1)
        stats[method] = scorer.stats.comparisons(clusters, v, {'metrics':['state', 'copy_source'],
                                                'controls':['previous']}, FAMILY)
    return stats


def main():
    args = setup.arguments()
    corpus, vectors, split, parent = base.prev.inputs(args)
    assert not set(corpus) & set(parent['split_dialogues']['test'])
    model = setup.load_model()
    heads, config, _, _, routed_heads = model
    def cases(fold):
        return base.prev.confidence.run_cases(corpus, vectors, split['roster'][fold], heads[0])
    def inputs(fold):
        return transform(previous.prepare(cases(fold), corpus, heads), corpus, model, lexicon)
    lexicon, support = forms.fit(cases('rank_fit'))
    matched = previous.refit_trippy(list(inputs('rank_fit')), heads)
    revised = (matched, *routed_heads[1:])
    artifact = args.output / 'value-form-heads.joblib'
    with atomic_binary(artifact) as f:
        joblib.dump((lexicon, matched), f, compress=3)
    atomic_json(args.output / 'value-form-freeze.json', {
        'candidate': sha(forms.__file__), 'runner': sha(__file__), 'setup': sha(setup.__file__),
        'base_freeze': sha(setup.FROZEN / 'development-freeze.json'),
        'heads': sha(artifact), 'family': FAMILY, 'fixed_address': True, 'unchanged_channel': .25,
        'read_floor': config['read_floor'], 'state_floor': config['state_gate'], 'source_floor': config['source_gate'],
        'fit_frames':len(split['roster']['rank_fit']), 'lexical_rules':support,
        'aliases':[[s, before, after] for (s, before), after in sorted(lexicon.aliases.items())]})
    print('Frozen', len(lexicon.grammars), 'typed rules and', len(lexicon.aliases), 'fit aliases', flush=True)
    for fold in ('gate_fit', 'select'):
        keys = split['roster'][fold]
        older = pairs(setup.FROZEN, fold + '-context-rows.json.gz')
        rows = []
        for (pub, past, turn), q, prep, _, _ in inputs(fold):
            rows.append(base.engine.tally(pub, past, turn, *revised, config['read_floor'], (.25,),
                                          prepared=prep, address=q)[.25])
        report = base.prev.prior.scorer.score(rows, {'roster':{'test':keys}, 'family':FAMILY,'bootstrap_draws':500000})
        report.pop('factorial_prediction_change_frames')
        report['stage'] = 'training_partition_' + fold
        report['change_for_each_method_at_same_address'] = compare(rows, older)
        base.prev.prior.dev.write_records(args.output / (fold + '-value-form-rows.json.gz'), rows)
        atomic_json(args.output / (fold + '-value-form-scores.json'), report)
        print(fold, report['scores_percent']['candidate'], flush=True)


if __name__ == '__main__':
    main()
