"""Freeze the clean-agreement rule and replay already-scored SGD cohorts from raw text."""

from argparse import ArgumentParser
from gzip import decompress
from pathlib import Path
import json

from collections import Counter
import joblib
import numpy as np

from benchmarks.results.edit_closure_sgd_clean_agreement_20261125 import audit
from experiments.io import atomic_json, sha


HISTORY = 'edit_closure_sgd_request_calibration_20261125/history/historical.json'
WITNESS = 'edit_closure_sgd_witness_replay_20261125/historical.json.gz'
RERANK = 'edit_closure_sgd_posterior_rerank_20261125/history/historical.json'
ROSTER = 'edit_closure_sgd_refit_screen_20261125/roster.json'
SOURCE = 'edit_closure_robust_20261124/sgd-confirmation.json'
METHOD = 'clean_agreement'
NEW_CONTROLS = ('mi_address_same_decoder', 'independent_address_same_decoder', 'posterior_rerank')
CONTROLS = (audit.REPLAY.METHOD, *audit.REPLAY.CONTROLS, *NEW_CONTROLS)
FAMILY = 2*len(CONTROLS)


def summarize(groups):
    total = {}
    for group, rows in groups.items():
        scores = np.asarray([[r['controls'][a] for a in CONTROLS] for r in rows])
        treatment = np.asarray([r['scores'][METHOD] for r in rows])
        delta = treatment[:, None]-scores
        delta[np.abs(delta) < audit.EPS] = 0.
        bands, dialogues = audit.REPLAY.archive.intervals(rows, delta, FAMILY)
        switched = [r for r in rows if r['addresses'][METHOD] != r['addresses']['ec2']]
        differences = [r['scores'][METHOD]-r['scores']['ec2'] for r in switched]
        events = {'switches': len(switched), 'gains': sum(x > audit.EPS for x in differences),
                  'losses': sum(x < -audit.EPS for x in differences),
                  'changed_clean_scores': sum(r['clean'][METHOD] != r['clean']['ec2'] for r in switched),
                  'new_clean_errors': sum(r['clean'][METHOD] < r['clean']['ec2'] for r in switched),
                  'actual_support_violations': sum(not r['actual_support'][r['addresses'][METHOD]] or
                                                   not r['actual_support'][r['addresses']['ec2']] for r in switched)}
        total[group] = {'frames': len(rows), 'dialogues': dialogues, 'percent': {METHOD: float(100*treatment.mean()),
                        **dict(zip(CONTROLS, (100*scores.mean(axis=0)).tolist(), strict=True))},
                        'paired_pp': dict(zip(CONTROLS, bands.tolist(), strict=True)), 'events': events,
                        'interval_outcomes': dict(Counter('positive' if low > 0 else 'negative' if high < 0 else 'contains_zero'
                                                          for _, low, high in bands))}
        print(group, len(rows), total[group]['percent'][METHOD], events, flush=True)
    return total


def run(paths):
    _, fixed, _, anchor, receipts, _ = audit.load_run(paths.data)
    ready = json.loads(paths.development.read_bytes())
    assert ready['source'] == sha(audit.__file__) and ready['rule'] == sha(audit.rule.__file__)
    assert ready['inputs'] == receipts and ready['read_budget'] == 1 and ready['rate'] == .25
    assert ready['margin'] == anchor['margin'] and ready['stage'] == 'existing_development_diagnostic'
    assert ready['anchor'] == sha(audit.RESULTS/audit.ANCHOR) and ready['controls'] == sha(audit.RESULTS/audit.CONTROL)
    dev = ready['summary']['all']
    if dev['paired_pp'][f'{METHOD}/ec2'][1] <= 0. or dev['events'][METHOD]['new_clean_errors']:
        raise ValueError('The new selector failed the frozen development screen')
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    inputs = {s: sha(audit.RESULTS/s) for s in (HISTORY, WITNESS, RERANK, ROSTER, SOURCE)}
    assert anchor['inputs']['cohorts'] == inputs[SOURCE] and anchor['inputs']['roster'] == inputs[ROSTER]
    assert anchor['inputs']['historical'] == inputs[HISTORY]
    atomic_json(lock, {'source': sha(__file__), 'development': sha(paths.development), 'policy': sha(audit.rule.__file__),
                       'method': METHOD, 'inputs': inputs, 'read_budget': 1, 'rate': .25, 'margin': ready['margin'],
                       'ci_family': FAMILY, 'stage': 'previously_scored_historical_diagnostic'})
    print('Frozen', METHOD, 'before opening historical outcomes', flush=True)
    old, rerank, roster, source = map(audit.read, (HISTORY, RERANK, ROSTER, SOURCE))
    witness = json.loads(decompress((audit.RESULTS/WITNESS).read_bytes()))
    assert set(old['summary']) == set(witness['records']) == set(rerank['summary']) == set(roster['roster'])
    assert old['freeze'] == sha((audit.RESULTS/HISTORY).with_name('freeze.json'))
    assert rerank['freeze'] == sha((audit.RESULTS/RERANK).with_name('freeze.json'))
    assert witness['freeze'] == sha((audit.RESULTS/WITNESS).with_name('freeze.json'))
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    assert reader_lock['datasets'] == source['datasets']
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    groups = {}
    for (group, partition), digest in zip(audit.budget.previous.screen.legacy.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, identity = audit.RANK.read_split(paths.data/partition, multi=True)
        assert identity == digest
        keep = set(roster['roster'][group])
        files = (anchor['records'][group], old['records'][group], witness['records'][group], rerank['records'][group])
        paired = [{tuple(r['key']): r for r in rows} for rows in files]
        assert all(paired[0].keys() == part.keys() for part in paired[1:])
        raw = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in keep}
        stream = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], raw, reader, calibration)
        rows = []
        for frame, _, _, prefix, _, _, dialogue, _ in stream:
            reference, before, match, update = (p.pop(frame.key) for p in paired)
            assert before['history'] == update['history'] == match['history'] == reference['history']
            assert before['address'] == update['address'] == reference['current'] == match['choices']['matched_ec2']
            assert before['target'] == update['target'] and before['observed'] == update['observed']
            assert before['observed'] == reference['evidence'][before['address']][0]
            contrast = {**match, 'addresses': match['choices']}
            record = audit.evaluate(dialogue, prefix, reference, contrast, fixed)
            assert abs(record['scores']['ec2']-before['scores'][audit.REPLAY.METHOD]) < audit.EPS
            record['controls'] = {**{name: before['scores'][name] for name in (audit.REPLAY.METHOD, *audit.REPLAY.CONTROLS)},
                                  'mi_address_same_decoder': record['scores']['mi_address'],
                                  'independent_address_same_decoder': record['scores']['independent_address'],
                                  'posterior_rerank': update['scores'][rerank['method']]}
            rows.append(record)
        assert not any(paired) and not raw and {r['key'][0] for r in rows} == keep
        groups[group] = rows
    assert {name: len(rows) for name, rows in groups.items()} == {'official': 1004, 'unused_multi_service': 978}
    atomic_json(paths.output/'historical.json', {'freeze': sha(lock), 'ci_family': FAMILY, 'method': METHOD,
                'stage': 'previously_scored_historical_diagnostic', 'summary': summarize(groups), 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for option in ('data', 'development', 'output'):
        cli.add_argument('--'+option, type=Path, required=True)
    run(cli.parse_args())
