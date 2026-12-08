"""Measure how much of the retained Frames state advantage requires a new plan after reading."""
from argparse import ArgumentParser
from inspect import getfile
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import audit_frames_read_information as information
from . import verify_frames_distinguishing_read as replay


ROOT = replay.prev.old.ROOT.parent / 'shared-public-start'
FAMILY = information.FAMILY + 128
ARMS = tuple(replay.prev.audit.ARMS)


def measure_frame(record, old, assets):
    public_frame = replay.study.design.public_record(record)
    pub, history, answer = public_frame[0].original[0]
    assert history is None and answer is None and list(pub.key) == old['key']
    address = tuple(old['q'])
    # Use the value reconstructed solely from earlier public acts and frame structure.
    guess = pub.bank[address[0]].get(address[1], ())
    decoder = replay.direct_decoder(public_frame, address, assets)
    public_plans = decoder(guess, {})
    fixed = public_plans['candidate']
    # The common plan is fully determined before opening this one cell.
    one = replay.route.locked_record(record, address)[0].original[0]
    assert len(one[1]) == 1 and set(one[1][0]['info']) == {address[1]}
    native = replay.prev.base.run.base.prev.native
    actual = native.read_log(one[1], address)
    truth = native.target(one[2], pub)
    alphabet = assets[5].get(address[1], {()})
    assert len(alphabet) == old['alphabet'] and sum(bool(x) for x in truth[1]) == old['endpoints']
    count = replay.prev.audit.count
    observed_plans = public_plans if guess == actual else decoder(actual, {})
    for arm in ARMS:
        assert count(observed_plans[arm], address, actual, truth)[0] == old['counts'][arm][0]
    # Exhaustive materialization independently checks the optimized uniform-noise calculation.
    clean = count(fixed, address, actual, truth)[0]
    uniform = np.sum([count(fixed, address, v, truth)[0] for v in alphabet], axis=0).tolist()
    optimized = replay.prev.base.ENGINE.decode.conditional_points(
        fixed, address, alphabet | {actual}, alphabet, actual, *truth)
    assert (clean, uniform) == optimized
    return dict(key=old['key'], endpoints=old['endpoints'], address=address,
                alphabet=len(alphabet), guess_matches=guess == actual,
                public={arm: count(public_plans[arm], address, guess, truth)[0] for arm in ARMS},
                common_locked=[clean, uniform], observed={arm: old['counts'][arm] for arm in ARMS})


def summarize(rows):
    observed = np.asarray([[replay.points(r['observed'][a], r['alphabet']) for a in ARMS]
                           for r in rows], dtype=float)
    public = np.asarray([[r['public'][a] for a in ARMS] for r in rows], dtype=float)
    locked = np.asarray([replay.points(r['common_locked'], r['alphabet']) for r in rows], dtype=float)
    units = [dict(key=[(r['key'][0],)], endpoints=r['endpoints']) for r in rows]
    def compare(scores, controls):
        return replay.prev.audit.stats.comparisons(
            units, scores, dict(metrics=['state', 'copy_source'], controls=controls), FAMILY)
    return {
        'observed_vs_common_locked': compare(np.stack((observed[:, 0], locked), axis=1), ['common_locked']),
        'public_only': compare(public, list(ARMS[1:])),
        'observed_one_read': compare(observed, list(ARMS[1:])),
        'read_minus_clean_public_by_arm': compare(observed-public, list(ARMS[1:])),
    }


def main(args):
    roster = replay.engine.run.ranking.check_inputs(args)
    parent = replay.prev.old.ROOT / 'rows.json'
    protocol = dict(code=sha(__file__), decoder=sha(replay.__file__), parent=sha(parent),
                    population='original rank_fit only', frames=len(roster), family=FAMILY,
                    intervention='Lock the full retained candidate decoded at the public shadow value. '
                    'Materialize its existing bindings at exactly the same observed address as the full system.',
                    public_reference='Each native arm decoded at the uncorrupted public shadow value.',
                    noise=.25, bootstrap_seed=19532, paired_dialogue_draws=500000,
                    interval_code=sha(getfile(replay.prev.audit.stats.english_intervals)))
    lock = ROOT / 'protocol.json'
    if lock.is_file():
        assert replay.prev.read(lock) == protocol
    else:
        atomic_json(lock, protocol)
    row_path = ROOT / 'rows.json'
    if row_path.is_file():
        archived_scores = ROOT / 'initial-receipts' / 'scores.json'
        if archived_scores.is_file():
            assert sha(row_path) == replay.prev.read(archived_scores)['rows']
        rows = replay.prev.read(row_path)
    else:
        prev, study = replay.prev, replay.study
        assets = (*study.inputs(args), joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),
                  joblib.load(study.PARENT/'heads.joblib'))
        rows = []
        for rec, old, key in zip(prev.audit.records(args.inputs), prev.read(parent), roster, strict=True):
            assert key == old['key']
            rows.append(measure_frame(rec, old, assets))
        atomic_json(row_path, rows)
    assert [r['key'] for r in rows] == roster
    result = dict(rows=sha(row_path), protocol=sha(lock), frames=len(rows),
                  dialogues=len({r['key'][0] for r in rows}), endpoints=sum(r['endpoints'] for r in rows),
                  public_guess_correct=sum(r['guess_matches'] for r in rows),
                  uniform_values_checked=sum(r['alphabet'] for r in rows), comparisons=summarize(rows))
    output = ROOT / 'scores.json'
    if output.is_file():
        assert replay.prev.read(output) == result
    else:
        atomic_json(output, result)
    print(output, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('inputs', 'archive', 'weights', 'cache'):
        parser.add_argument('--'+arg, type=Path, required=True)
    main(parser.parse_args())
