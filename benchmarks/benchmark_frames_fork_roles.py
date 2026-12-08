"""Test shared public fork-role evidence with the original one-read Frames decoder."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_ordered_bindings as prev
from . import edit_closure_frames_data as data
from . import edit_closure_frames_fork_roles as roles

ROOT = prev.ROOT.with_name('edit_closure_frames_fork_roles_20261207')
ARMS = ('candidate', 'fixed_plan', 'rules_on_independent', 'trippy_mpnet')
TARGET = ('switch_frame', 'request_compare')
FAMILY = 6464


def protocol():
    return dict(scope='Original rank_fit only. No previous test, selection, or confirmation scores.',
        design='Use the public schema at frame birth, relations to the initial proposal, and differential field matches to public text and reference cues. Rank with a residual conditional logit. Separate the three dialogue rotations. On each rotation choose shrinkage by exchanging the two remaining folds. Fit on all reference actions, apply in the full decoder only to switch_frame and request_compare.',
        intervention='Preserve the previously committed address and start in all four arms. Exchange the prior inside the frozen report likelihood. A new proposal must cross the existing source margin as a result of the one response. If there is no newly licensed move preserve the previous policy. Supply every new licensed proposal to the original three decoding pipelines and the complete system; also retain native controls.',
        primary='Two metrics versus all three shared controls; for advancement require positive adjusted source lower bound vs previous full candidate and no loss of state accuracy. Raw public source rankings separately audited before the read. Existing thresholds and independent verification requirement stand.',
        thresholds=prev.read(prev.identity.PARENT/'protocol.json')['thresholds'], family=FAMILY, draws=500000,
        parent=sha(prev.old.ROOT/'scores.json'), public_model=sha(roles.__file__), runner=sha(__file__))


def check_inputs(args):
    lock = prev.read(prev.identity.PARENT/'protocol.json')
    assert (sha(args.inputs), sha(args.archive), sha(args.cache/'dstc9-250.npz')) == (
        lock['inputs'], lock['archive'], lock['reader'])
    assert prev.read(prev.old.ROOT/'scores.json')['models'] == sha(prev.old.ROOT/'models.joblib')
    assert prev.read(prev.old.ROOT/'scores.json')['rows'] == sha(prev.old.ROOT/'rows.json')
    return prev.read(data.RESULTS/'edit_closure_frames_confidence_20261206/split.json')['roster']['rank_fit']


def train(args, roster):
    dialogues = data.original(args.archive)
    source = prev.read(prev.ROOT/'source-opportunities/observations.json')
    anchor = {tuple(r['key']): r for r in source}
    positions, keys = [], []
    relationships = Counter()
    for record in prev.audit.records(args.inputs):
        pub, _, turn = record[0].original[0]
        d, t = pub.key
        keys.append([d, t])
        if not pub.links:
            continue
        hist = roles.public_history(dialogues[d]['turns'][:t])
        targets = prev.base.run.base.prev.native.target(turn, pub)[1]
        positions.extend(roles.designs(record, hist, prev.base.run.partition(d), targets))
        for hit in anchor.get(pub.key, {}).get('details', ()):
            if hit['right_methods'] or hit['action'] not in TARGET:
                continue
            relation = roles.role(hit['source'], hit['candidate'], hist)
            relationships[hit['action'] + '/' + relation] += 1
    assert keys == roster
    models, priors = roles.crossfit(positions)
    with atomic_binary(ROOT/'heads.joblib', replace=False) as f:
        joblib.dump(models, f, compress=3)
    predictions, totals = [], defaultdict(Counter)
    units = {tuple(key): dict(key=[(key[0],)], endpoints=0) for key in roster}
    values = defaultdict(lambda: np.zeros((2, 2)))
    for r in positions:
        p = priors[r.key, r.position]
        predictions.append(dict(key=r.key, i=r.position, ids=r.ids, start=r.ids[r.start], action=r.action,
                                p=p.tolist(), truth=r.ids[r.target], fold=r.rotation))
        if r.ids[r.target] and r.action in TARGET:
            a, b = int(p.argmax()==r.target), int(r.prior.argmax()==r.target)
            values[r.key][:, 1] += (a, b)
            units[r.key]['endpoints'] += 1
            for name in (r.action, 'both'):
                totals[name].update(positions=1, new=a, old=b, helped=a*(1-b), harmed=b*(1-a))
    atomic_json(ROOT/'public-priors.json', predictions)
    for key in units:
        _ = values[key]
    report = prev.audit.stats.comparisons(list(units.values()), np.array([values[k] for k in units]),
        dict(metrics=['state', 'copy_source'], controls=['original_public_prior']), FAMILY)['copy_source']
    atomic_json(ROOT/'public-scores.json', dict(heads=sha(ROOT/'heads.joblib'), priors=sha(ROOT/'public-priors.json'),
        protocol=sha(ROOT/'protocol.json'), numerator=totals, public_comparison=report, common_errors=relationships,
        shrinkage=[models[k][1] for k in range(3)]))


def revised_probe(old, newprior, original, start):
    oldp = np.asarray(original, dtype=float)
    # Recondition the same normalized noisy field law on a different public prior.
    # An original class with literally zero support must retain zero support.
    p = np.where(oldp > 0, newprior, 0.)
    p = p / p.sum()
    ratio = np.divide(p, oldp, where=oldp>0, out=np.zeros_like(p))
    joint = old.posterior * ratio
    post = joint / joint.sum(axis=1, keepdims=True)
    inc = old.ids.index(start)
    decisions = [prev.base.exp.field.move(p, v, inc) for v in post]
    return prev.identity.binary.Probe(old.field, old.ids, post,
        np.array([old.ids[j] for j, _ in decisions]), np.array([g for _, g in decisions]))


def compare(rows):
    arms = [*ARMS, 'previous_candidate', 'native_independent', 'native_trippy']
    values, units = [], []
    for r in rows:
        units.append(dict(key=[(r['key'][0],)], endpoints=r['endpoints']))
        scores = []
        for name in arms:
            clean, uniform = np.asarray(r['counts'][name])
            scores.append((3*r['alphabet']*clean + uniform) / (4*r['alphabet']))
        values.append(scores)
    return prev.audit.stats.comparisons(units, np.array(values), dict(metrics=['state', 'copy_source'], controls=arms[1:]), FAMILY)


def score(args, roster):
    lock = prev.read(ROOT/'public-scores.json')
    assert lock['priors'] == sha(ROOT/'public-priors.json') and lock['heads']==sha(ROOT/'heads.joblib')
    priors = {(tuple(r['key']), r['i']): r for r in prev.read(ROOT/'public-priors.json')}
    h, split, reader, _, fitted = prev.audit.training.inputs(args)
    assert roster == split['roster']['rank_fit']
    state = joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    native = joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    parents = prev.read(prev.old.ROOT/'rows.json')
    heads = joblib.load(prev.old.ROOT/'models.joblib')
    rows = []
    for record, r, key in zip(prev.audit.records(args.inputs), parents, roster, strict=True):
        frame, _, _, local = record
        pub, past, turn = frame.original[0]
        assert pub.key == tuple(key) == tuple(r['key'])
        q, n = tuple(r['q']), r['alphabet']
        stats = Counter()
        counts = {a: np.array(r['counts'][a], dtype=int) for a in ARMS}
        candidates = []
        for i, l in enumerate(pub.links):
            if l.action in TARGET:
                ref = priors[pub.key, i]
                assert ref['ids'] == list(frame.original[2][1][2]) and ref['start'] == frame.original[2][2][True][1][i]
                candidates.append((i, ref))
        if candidates:
            alphabet = set(h[0][-1].get(q[1], ((),)))
            assert n == len(alphabet)
            real = prev.base.run.base.prev.native.read_log(past, q)
            truth = prev.base.run.base.prev.native.target(turn, pub)
            imputer, law, *_ = heads[r['rotation']]
            field, old, _ = prev.old.menu.proposals(frame, q, local, imputer, law, alphabet)
            new = {i: revised_probe(old[i], np.asarray(row['p']), frame.ordering[1][i], row['start'])
                   for i, row in candidates}
            for i, ref in candidates:
                assert ref['truth'] == truth[1][i]
            affected = [v for v in sorted(alphabet | {real}) if any(b.delta[field.column(v)] > .25 for b in new.values())]
        else:
            affected = []
        if affected:
            fresh, _ = prev.snapshot.mem.new_frame(frame, q, local, fitted, h)
            (pub, _, _), _, prep, *_ = fresh.original
            run = prev.base.ENGINE.compile_one(pub, h[0], h[1], h[3], h[4], h[5], .30,
                trip=True, prepared=prep, address=q)
            sensors = prev.base.exp.field.channels(native, {q: frame.menu.get(q, ())}, h[0][-1]).get(q, ())
            embed = h[0][3].pca.transform(pub.embedding[None, :])[0, :8]
            for v in affected:
                k = field.column(v)
                raw, _ = prev.base.exp.amend(pub, q, v, run[2](v), prep, fresh.ordering[1], sensors, h)
                for i, b in enumerate(old):
                    if b.delta[k] > .25:
                        raw = prev.base.replace_switch(pub, q, v, prep, raw, b, i, h)
                before = prev.identity.binary.decoded(pub, q, v, raw, fresh, h, reader, embed, state)
                for i, b in new.items():
                    if b.delta[k] > .25:
                        raw = prev.base.replace_switch(pub, q, v, prep, raw, b, i, h)
                        if v == real:
                            stats['factual_licensed'] += 1
                after = prev.identity.binary.decoded(pub, q, v, raw, fresh, h, reader, embed, state)
                for a in ARMS:
                    s, _, refs = prev.audit.count(before[a], q, v, truth)
                    score, _, updated = prev.audit.count(after[a], q, v, truth)
                    if v == real:
                        assert s == r['counts'][a][0]
                        if a=='candidate':
                            for y, prevref, newref in zip(truth[1], refs, updated, strict=True):
                                if y and prevref != newref:
                                    stats.update(factual_changed=1, helped=int(y==newref), harmed=int(y==prevref))
                    counts[a] += np.outer([v==real, v in alphabet], np.subtract(score, s))
            stats['frames_with_reachable_license'] = 1
        out = {a: val.tolist() for a, val in counts.items()}
        for a, original in (('previous_candidate', 'candidate'), ('native_independent','rules_on_independent'), ('native_trippy','trippy_mpnet')):
            out[a] = r['counts'][original]
        assert out['fixed_plan'] == r['counts']['fixed_plan']
        rows.append(dict(key=key, q=q, alphabet=n, endpoints=r['endpoints'], counts=out, stats=stats))
    atomic_json(ROOT/'paired-rows.json', rows)
    diag = Counter()
    for row in rows:
        diag.update(row['stats'])
    atomic_json(ROOT/'scores.json', dict(public=sha(ROOT/'public-scores.json'), paired=sha(ROOT/'paired-rows.json'),
        protocol=sha(ROOT/'protocol.json'), outcomes=compare(rows), diagnostics=diag))
    print('Completed full comparison.', diag, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('inputs', 'archive', 'cache', 'weights'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('stage', choices=('fit', 'score'))
    args = parser.parse_args()
    roster = check_inputs(args)
    if args.stage == 'fit':
        atomic_json(ROOT/'protocol.json', protocol())
        train(args, roster)
    else:
        assert prev.read(ROOT/'protocol.json') == protocol()
        score(args, roster)


if __name__ == '__main__':
    main()
