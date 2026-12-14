"""Verify all five strata and adjust comparisons across the full family."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha


def summary(rows, metrics, family, *, count='frames'):
    groups = defaultdict(lambda: np.zeros(len(metrics)+1))
    for row in rows:
        block = groups[row['dialogue']]
        block[0] += row[count] if count != 'frames' else 1.
        block[1:] += [row['expected']['replan']-row['expected'][m] for m in metrics]
    matrix = np.asarray([groups[k] for k in sorted(groups)])
    rng = np.random.default_rng(48393)
    outcomes = np.concatenate([matrix[rng.integers(len(matrix),size=(100,len(matrix)))].sum(axis=1) for _ in range(160)])
    denominator = matrix[:,0].sum()
    if denominator == 0 or np.any(outcomes[:,0] == 0):
        raise ValueError('The paired bootstrap requires scored observations in every draw')
    results = {}
    for i, m in enumerate(metrics,1):
        samples = outcomes[:,i]/outcomes[:,0]
        results[m] = {'delta':float(matrix[:,i].sum()/denominator),
                      'ci95':np.quantile(samples,[.025,.975]).tolist(),
                      'family_ci95':np.quantile(samples,[.025/family,1.-.025/family]).tolist()}
    report = {'frames':len(rows), 'dialogues':len(matrix),
              'accuracy':{m:float(np.sum([r['expected'][m] for r in rows])/denominator)
                          for m in ('replan',*metrics)}, 'contrasts':results}
    if count != 'frames':
        report[count] = int(denominator)
    return report


def by_key(rows, fields):
    indexed = {tuple(r[k] for k in fields):r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError('Duplicate evaluation unit')
    return indexed


def audit(paths):
    five = json.loads(paths.five.read_bytes())['records']
    sgd = json.loads(paths.sgd.read_bytes())['records']
    read_history = json.loads(paths.prior_five.read_bytes())['records']
    sgd_history = json.loads(paths.prior_sgd.read_bytes())['results']['0.25']['records']
    independent = json.loads(paths.independent.read_bytes())['records']
    result = {}
    supplementary = {}
    family = 25
    supplemental_family = 21
    five_fields = ('dialogue','turn')
    sgd_fields = ('dialogue','service','turn')
    current_controls = ('frozen','mi','ec2','analytic','learned')
    assert five.keys() == read_history.keys() == independent.keys()
    assert sgd.keys() == sgd_history.keys()
    for cohort,rows in five.items():
        known = by_key(read_history[cohort],five_fields)
        independent_rows = by_key(independent[cohort],five_fields)
        actual = by_key(rows,five_fields)
        assert known.keys() == independent_rows.keys() == actual.keys()
        comparisons, independent_scores, sources = [], [], []
        for key,row in actual.items():
            ref = known[key]
            control = independent_rows[key]
            assert row['reference'] == ref['reference'] and row['sources'] == ref['source_targets']
            assert row['reference'] == control['reference'] and row['sources'] == control['reference_sources']
            assert row['endpoints'] == control['source_labels']
            for m in current_controls:
                alias = 'replan' if m == 'learned' else m
                assert row['methods'][m] == ref['reads'][ref['pick'][alias]]
            assert row['methods']['replan'] in ref['reads']
            exact = {m:r['exact'] for m,r in row['methods'].items()}
            comparisons.append({'dialogue':row['dialogue'], 'expected':exact})
            independent_scores.append({'dialogue':row['dialogue'],
                                       'expected':{'replan':exact['replan'], 'independent':control['expected']['independent']}})
            sources.append({'dialogue':row['dialogue'], 'endpoints':row['endpoints'],
                            'expected':{**{m:r['source'] for m,r in row['methods'].items()},
                                        'independent':control['source']['independent']}})
        result[cohort] = summary(comparisons,current_controls,family)
        supplementary[cohort] = {'independent_exact':summary(independent_scores,('independent',),supplemental_family),
                                 'source':summary(sources,(*current_controls,'independent'),supplemental_family,count='endpoints')}
    for cohort,rows in sgd.items():
        known = by_key(sgd_history[cohort],sgd_fields)
        actual = by_key(rows,sgd_fields)
        assert known.keys() == actual.keys()
        for key,r in actual.items():
            ref = known[key]
            assert r['history'] == ref['history']
            for m in ('analytic','mi','ec2','learned_control'):
                assert r['selected'][m] == ref['chosen'][m] and r['expected'][m] == ref['expected'][m]
            assert all(0<=q<len(r['history']) for q in r['selected'].values())
        result['sgd_'+cohort] = summary(rows,('analytic','mi','ec2','learned_control','matched_all_labels'),family)
    for s,report in result.items():
        print(s,report,flush=True)
    atomic_json(paths.output, {'family':family,'strata':result,
                              'supplementary_family':supplemental_family,'supplementary':supplementary,
                              'source_five':sha(paths.five),'source_sgd':sha(paths.sgd),
                              'independent_source':sha(paths.independent)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('five','sgd','prior_five','prior_sgd','independent','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    audit(cli.parse_args())
