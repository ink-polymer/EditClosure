"""Isolate decision coupling and the remaining source information in a single Frames read."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linprog

from experiments.io import atomic_json, sha
from . import fit_frames_value_calibration as calibration

run = calibration.run
prev = run.prev
ROOT = calibration.ROOT / 'projection'
FAMILY = calibration.FAMILY + 128
HEADS = ('calibrated', 'legacy', 'binary', 'blind', 'full')


def max_margin(prior, rows, mass, noise, target, incumbent):
    """Best MAP margin over all clean source/value couplings with given marginals."""
    joint_noise = .25 * noise * prior
    total = .75 * mass + .25 * noise
    if total <= 0:
        return None
    allocation = min(rows[target], mass)
    target_score = .75 * allocation + joint_noise[target]
    caps = np.minimum(rows, (target_score - joint_noise) / .75)
    if np.any(caps < -1e-12):
        return None
    others = np.ones(len(prior), dtype=bool)
    others[[target, incumbent]] = False
    least = max(0., mass - allocation - np.maximum(0, caps[others]).sum())
    if least > caps[incumbent] + 1e-12:
        return None
    return (target_score - .75 * least - joint_noise[incumbent]) / total


def check_margin():
    rng = np.random.default_rng(67251)
    for case in range(320):
        n = int(rng.integers(2, 11))
        p = rng.dirichlet(np.ones(n))
        rows = p * rng.random(n)
        y, c = rng.choice(n, 2, replace=False)
        m = rows.sum() * rng.random()
        nu = rng.random()
        if case % 4 == 0:
            m = 0. if case % 8 == 0 else rows.sum()
        if case % 9 == 0:
            nu = 0.
        if not (m or nu):
            assert max_margin(p, rows, m, nu, y, c) is None
            continue
        a = np.eye(n)
        a[:, y] -= 1
        obj = np.zeros(n)
        obj[c], obj[y] = 1, -1
        lp = linprog(obj, A_ub=a, b_ub=(nu/3)*(p[y]-p), A_eq=np.ones((1,n)),
                     b_eq=[m], bounds=[(0,r) for r in rows])
        result = max_margin(p, rows, m, nu, y, c)
        if lp.success:
            np.testing.assert_allclose(result, (-.75*lp.fun+.25*nu*(p[y]-p[c]))/(.75*m+.25*nu), atol=1e-7)
        else:
            assert lp.status == 2 and result is None


def source_limits(diag, calibrated, value, gold):
    counts = Counter()
    for i, c, p, coarse, joint, _, field in diag:
        if not gold[i]:
            continue
        counts['target_labels'] += 1
        y, z = field.ids.index(gold[i]), field.column(value)
        if y == c:
            continue
        counts['wrong_incumbent'] += 1
        if p[y] - p[c] > .25:
            counts['already_over_pre_read_limit'] += 1
            continue
        same = field.bit == field.bit[z]
        rows = (joint[:, same].sum(axis=1) - .25 * p * field.noise[same].sum()) / .75
        mass = (joint[:, z].sum() - .25 * field.noise[z]) / .75
        assert min(rows) >= -1e-11 and -1e-11 <= mass <= rows.sum() + 1e-11
        margin = max_margin(p, np.maximum(0,rows), max(0,mass), field.noise[z], y, c)
        fine = joint[:,z]/joint[:,z].sum()
        if fine.argmax() == y:
            assert margin is not None and margin + 1e-9 >= fine[y] - fine[c]
        counts['coupling_upper_cross'] += int(margin is not None and margin > .25 + 1e-10)
        bit = coarse[field.bit[z]]
        counts['binary_cross'] += int(bit.argmax()==y and bit[y]-bit[c]>.25)
        counts['full_cross'] += int(fine.argmax()==y and fine[y]-fine[c]>.25)
        probe = calibrated[i]
        counts['calibrated_cross'] += int(probe.delta[z]>.25 and probe.predicted[z]==gold[i])
    return counts


def choose_sources(options, marginals):
    """Shared utility and deterministic tie order for whole and coordinate-wise choice."""
    def utility(i, f):
        return marginals[i].get(f, 0.) if f else 0.
    whole = max(range(len(options)), key=lambda j:sum(utility(i,f) for i,f in enumerate(options[j])))
    independent = tuple(max(seq, key=lambda f:utility(i,f)) for i,seq in enumerate(zip(*options,strict=True)))
    benefit = sum(utility(i,a)-utility(i,b) for i,(a,b) in enumerate(zip(independent,options[whole],strict=True)))
    assert benefit >= -1e-10
    return whole, independent, benefit


def replay(rec, q, bases, alpha, ref, heads, weights, assets, certified):
    frame, _, _, local = rec
    pub, past, turn = frame.original[0]
    h, fitted, reader, state, native, saved = assets
    ids = frame.original[2][1][2]
    spec = run.fit.model.questions(frame,local).get(q)
    full, blind, _, diag = run.model.options(rec, spec, ref, *heads, alpha)
    bit, _ = run.fit.options(rec,spec,ref,heads[0],alpha)
    theta = weights[1+calibration.GROUPS.index(spec.cue)] if spec else np.array([1.,0.,0.])
    cal, _ = calibration.sources(pub.key, diag, theta)
    probes = (cal, {}, bit, blind, full)
    real = prev.base.run.base.prev.native.read_log(past,q)
    gold = prev.base.run.base.prev.native.target(turn,pub)
    limits = source_limits(diag,cal,real,gold[1])
    support = sorted(alpha|{real})
    branches = [v for v in support if any(b.delta[b.field.column(v)]>.25 for head in probes for b in head.values())]
    counts = {name:np.array(bases['legacy']).copy() for name in (*HEADS,'closed','projected','oracle')}
    audit = Counter()
    witness = []
    if branches:
        _, old, _ = prev.old.menu.proposals(frame,q,local,*saved[:2],alpha)
        fresh, _ = prev.snapshot.mem.new_frame(frame,q,local,fitted,h)
        (pub, _, _), committed, prep, *_ = fresh.original
        assert committed == q
        compiled = prev.base.ENGINE.compile_one(pub,h[0],h[1],h[3],h[4],h[5],.30,trip=True,prepared=prep,address=q)
        emb = h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
        sensors = prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
        for value in branches:
            raw, _ = prev.base.exp.amend(pub,q,value,compiled[2](value),prep,fresh.ordering[1],sensors,h)
            for i,b in enumerate(old):
                if b.delta[b.field.column(value)]>.25:
                    raw = prev.base.replace_switch(pub,q,value,prep,raw,b,i,h)
            options, scores = [], []
            decoded = {}
            for head in probes:
                changed = tuple(i for i,b in head.items() if b.delta[b.field.column(value)]>.25)
                signature = tuple((i,tuple(head[i].posterior[head[i].field.column(value)])) for i in changed)
                if signature not in decoded:
                    updated = raw
                    for i in changed:
                        updated = prev.base.replace_switch(pub,q,value,prep,updated,head[i],i,h)
                    plan = prev.identity.binary.decoded(pub,q,value,updated,fresh,h,reader,emb,state)['candidate']
                    score, _, refs = prev.audit.count(plan,q,value,gold)
                    decoded[signature] = (refs,score)
                refs,score = decoded[signature]
                options.append(refs)
                scores.append(score)
            posterior = [dict(zip(ids,p,strict=True)) for p in frame.ordering[1]]
            for i,b in cal.items():
                posterior[i] = dict(zip(b.ids,b.posterior[b.field.column(value)],strict=True))
            whole,independent,gap = choose_sources(options,posterior)
            actual = lambda refs: sum(bool(y) and a==y for a,y in zip(refs,gold[1],strict=True))
            projected = [scores[whole][0],actual(independent)]
            oracle = [scores[whole][0],max(s[1] for s in scores)]
            method_scores = [*scores,scores[whole],projected,oracle]
            original = np.array(scores[HEADS.index('legacy')])
            if value == real:
                np.testing.assert_array_equal(original,bases['legacy'][0])
            for name, pair in zip(counts,method_scores,strict=True):
                counts[name] += np.outer([value==real,value in alpha],np.array(pair)-original)
            audit['replayed_responses'] += 1
            if len(set(options))>1:
                audit['distinct_source_vectors'] += 1
                audit['factual_distinct_source_vectors'] += int(value==real)
                audit['separately_selected_outside_whole_menu'] += int(independent not in options)
                audit['strict_estimated_source_utility_gap'] += int(gap>1e-10)
                witness.append(dict(factual=value==real, replacement=value in alpha, vectors=[list(map(int,s)) for s in options],
                                    selected=whole, independent=list(map(int,independent)),scores=scores, gap=gap))
    for name, archived in zip(HEADS, (certified['counts']['candidate'],bases['legacy'],bases['bit'],bases['blind'],
                                      bases['arms']['candidate']),strict=True):
        np.testing.assert_array_equal(counts[name],archived)
    return dict(q=q,n=len(alpha),counts={a:counts[a].tolist() for a in ('closed','projected','oracle')},
                limits=dict(limits),diagnostic=dict(audit),witness=witness)


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ('inputs','archive','cache','weights'):
        cli.add_argument('--'+key,required=True,type=Path)
    args=cli.parse_args()
    roster=run.ranking.check_inputs(args)
    check_margin()
    menus=prev.read(run.ROOT/'menus.json')
    decisions=prev.read(calibration.ROOT/'choices.json')
    panels=prev.read(run.ROOT/'interventions.json')
    outcomes=prev.read(calibration.ROOT/'outcomes.json')
    outcome_hash=sha(calibration.ROOT/'outcomes.json')
    assert outcome_hash==prev.read(calibration.ROOT/'report.json')['scored']
    protocol=dict(scope='rank_fit only; frozen routed and prospective nominated address replays',
                  selection='Maximize the sum of calibrated non-null source posterior masses over complete plans emitted by calibrated, legacy, bit, blind, or full heads in the listed tie order. In the coordinate control choose from their projections using the same marginal utility, with the same state as the chosen whole plan. The separate oracle chooses the best whole source score with true labels only for evaluation.',
                  thresholds=prev.read(calibration.ROOT/'protocol.json')['thresholds'], family=FAMILY,
                  decisions=sha(calibration.ROOT/'choices.json'),calibrated_outcomes=outcome_hash,
                  inputs=sha(args.inputs),runner=sha(__file__))
    atomic_json(ROOT/'protocol.json',protocol)
    assert protocol['decisions']==prev.read(calibration.ROOT/'choice-lock.json')['choices']
    assert sha(run.ROOT/'interventions.json')==prev.read(run.ROOT/'scores-lock.json')['interventions']
    h,split,reader,_,fitted=prev.audit.training.inputs(args)
    assert roster==split['roster']['rank_fit']==[m['key'] for m in menus]
    vocab={s:set(v) for s,v in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{s:r[s] for s in ('p','start')} for r in prev.read(run.ranking.ROOT/'public-priors.json')}
    binary=joblib.load(run.fit.ROOT/'heads.joblib')
    full=joblib.load(run.ROOT/'heads.joblib')
    weights=joblib.load(calibration.ROOT/'weights.joblib')
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    saved=joblib.load(prev.old.ROOT/'models.joblib')
    rows=[]
    for rec,m,d,p,o in zip(prev.audit.records(args.inputs),menus,decisions,panels,outcomes,strict=True):
        pub=rec[0].original[0][0]
        assert list(pub.key)==m['key']==d['key']==p['key']==o['key']
        k=m['k']; j=calibration.part(pub.key[0])
        assert k==prev.base.run.partition(pub.key[0])
        indices={'chosen':d['index'],'forced':next((t for t,a in enumerate(m['actions']) if a['q']==m['full']),0)}
        cached={}; row=dict(key=m['key'],labels=o['labels'])
        for kind,idx in indices.items():
            q=tuple(m['actions'][idx]['q'])
            assert list(q)==p['actions'][idx]['q']==o[kind]['q'] and q in pub.menu
            if q not in cached:
                cached[q]=replay(rec,q,p['actions'][idx],vocab.get(q[1],{()}),ref,(binary[k],full[k]),
                                 weights[k,(j+1)%3],(h,fitted,reader,state,native,saved[k]),o[kind])
            row[kind]=cached[q]
        rows.append(row)
    atomic_json(ROOT/'replay.json',rows)
    controls=['projected','calibrated',*run.ARMS[1:],'oracle']
    units=[dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in rows]
    reports={}
    for mode in ('chosen','forced'):
        values=[]; limits=Counter(); diagnostic=Counter()
        for row,o in zip(rows,outcomes,strict=True):
            a=row[mode]; old=o[mode]; n=a['n']; new=a['counts']
            counts=[new['closed'],new['projected'],old['counts']['candidate'],
                    *[old['counts'][t] for t in run.ARMS[1:]],new['oracle']]
            values.append([calibration.evaluator.point(c,n) for c in counts])
            limits.update(a['limits']);diagnostic.update(a['diagnostic'])
            diagnostic['frames_with_distinct_sources']+=int(bool(a['witness']))
        stats=prev.audit.stats.comparisons(units,np.array(values,dtype=float),dict(metrics=['state','copy_source'],
                                           controls=controls),FAMILY)
        reports[mode]=dict(results=stats,source_limits=dict(limits),diagnostic=dict(diagnostic))
    atomic_json(ROOT/'report.json',dict(reports=reports,rows=sha(ROOT/'replay.json'),lp_checks=320,
                                        protocol=sha(ROOT/'protocol.json')))


if __name__=='__main__':
    main()
