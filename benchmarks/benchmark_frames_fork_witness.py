"""Fit a prospective contrastive-field read and replay the admitted one-read policy."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_fork_roles as ranking
from . import edit_closure_frames_fork_witness as model

prev = ranking.prev
ROOT = ranking.ROOT/'witness'
FAMILY = ranking.FAMILY + 128


def potential(record, fallback):
    pool = model.questions(record[0], record[3])
    best = max(pool, key=lambda q:(pool[q].priority, q==fallback), default=None)
    return pool.get(best), pool.get(fallback)


def options(rec, query, ref, heads, alpha):
    if query is None:
        return {}, 0.
    frame, _, _, local = rec
    pub = frame.original[0][0]
    ids = list(frame.original[2][1][2])
    noise = sum(query.column(v) for v in alpha)/len(alpha)
    result = {}
    total = 0.
    marg = None
    for i, link in enumerate(pub.links):
        if link.action not in ranking.TARGET:
            continue
        row = ref[pub.key, i]
        p = np.array(row['p'])
        inc = ids.index(row['start'])
        features, context = model.designs(frame, local, query, i)
        post, mass = model.conditional(p, features, context, heads, noise)
        if marg is not None:
            assert abs(mass - marg) < 1e-12
        marg = mass
        acts = [prev.base.exp.field.move(p, a, inc) for a in post]
        pred = [ids[j] for j, _ in acts]
        gains = np.array([g for _, g in acts])
        result[i] = prev.identity.binary.Probe(query, ids, post, pred, gains)
        for a, ((j, margin), weight) in enumerate(zip(acts, [1-mass, mass], strict=True)):
            if margin > .25:
                total += weight * (post[a, j] - (post[a, inc] if ids[inc] else 0.))
    return result, total


def impact(opts, value, truth, starts):
    out = Counter()
    for i, b in opts.items():
        k = b.field.column(value)
        if b.delta[k] > .25 and truth[i]:
            out['licensed'] += 1
            out['corrected'] += int(b.predicted[k] == truth[i] and starts[i] != truth[i])
            out['harmed'] += int(b.predicted[k] != truth[i] and starts[i] == truth[i])
    return out


def fit(records, parents):
    blocks = defaultdict(list)
    receipt = []
    for rec, r in zip(records, parents, strict=True):
        frame, _, _, local = rec
        pub, past, turn = frame.original[0]
        fallback = tuple(r['q'])
        best, _ = potential(rec, fallback)
        q = best.address if best else fallback
        assert q in pub.menu
        # Every frame commits to one address. Multiple reference labels within
        # the frame reuse the same outcome and have total supervision weight one.
        v = prev.base.run.base.prev.native.read_log(past, q)
        y = prev.base.run.base.prev.native.target(turn, pub)[1]
        use = [i for i, link in enumerate(pub.links) if link.action in ranking.TARGET] if best else []
        fold = prev.base.run.partition(pub.key[0])
        for i in use:
            xs, x = model.designs(frame, local, best, i)
            col = frame.original[2][1][2].index(y[i])
            blocks[fold].append((xs[col], x, best.column(v), 1/len(use)))
        receipt.append(dict(key=pub.key, q=q, fold=fold, anchor=fallback, links=len(use),
                            kind=best.cue if best else None, hit=best.column(v) if best else None))
    heads = {k:model.fit([row for j in blocks if j!=k for row in blocks[j]]) for k in range(3)}
    with atomic_binary(ROOT/'heads.joblib', replace=False) as f:
        joblib.dump(heads, f)
    atomic_json(ROOT/'training.json', receipt)
    return heads


def add_branch(rec, q, candidates, base_counts, h, fitted, reader, state, sensors, saved, alpha):
    frame, _, _, local = rec
    pub, past, turn = frame.original[0]
    observed = prev.base.run.base.prev.native.read_log(past, q)
    truth = prev.base.run.base.prev.native.target(turn, pub)
    branches = [v for v in sorted(alpha|{observed}) if any(
        b.delta[b.field.column(v)]>.25 for b in candidates.values())]
    counts = {a:np.asarray(base_counts[a]).copy() for a in ranking.ARMS}
    diag = Counter()
    if branches:
        imp, w, *_ = saved
        _, legacy, _ = prev.old.menu.proposals(frame, q, local, imp, w, alpha)
        fresh, _ = prev.snapshot.mem.new_frame(frame, q, local, fitted, h)
        (pub, _, _), _, prep, *_ = fresh.original
        compiled = prev.base.ENGINE.compile_one(pub, h[0], h[1], h[3], h[4], h[5], .30,
                                                trip=True, prepared=prep, address=q)
        emb = h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
        for v in branches:
            raw, _ = prev.base.exp.amend(pub, q, v, compiled[2](v), prep, fresh.ordering[1], sensors, h)
            for i, b in enumerate(legacy):
                if b.delta[b.field.column(v)] > .25:
                    raw = prev.base.replace_switch(pub, q, v, prep, raw, b, i, h)
            original = prev.identity.binary.decoded(pub,q,v,raw,fresh,h,reader,emb,state)
            for i, b in candidates.items():
                if b.delta[b.field.column(v)] > .25:
                    raw = prev.base.replace_switch(pub, q, v, prep, raw, b, i, h)
            current = prev.identity.binary.decoded(pub,q,v,raw,fresh,h,reader,emb,state)
            for a in ranking.ARMS:
                old, _, refs = prev.audit.count(original[a],q,v,truth)
                new, _, updated = prev.audit.count(current[a],q,v,truth)
                if v==observed:
                    assert old==base_counts[a][0]
                    if a=='candidate':
                        for y, left, right in zip(truth[1], refs, updated, strict=True):
                            if y and left!=right:
                                diag.update(changed=1, helped=int(y==right), harmed=int(y==left))
                counts[a] += np.outer([v==observed, v in alpha], np.subtract(new,old))
    return {a:x.tolist() for a,x in counts.items()}, diag


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','weights','cache'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    roster=ranking.check_inputs(args)
    parents=prev.read(prev.old.ROOT/'rows.json')
    ref={(tuple(r['key']),r['i']):r for r in prev.read(ranking.ROOT/'public-priors.json')}
    assert sha(ranking.ROOT/'public-priors.json')==prev.read(ranking.ROOT/'public-scores.json')['priors']
    atomic_json(ROOT/'protocol.json',dict(runner=sha(__file__),model=sha(model.__file__),prior=sha(ranking.ROOT/'public-priors.json'),
        parent=sha(prev.old.ROOT/'scores.json'), rosters='Use only rank_fit; cross-fit likelihood heads by dialogue. Legacy upstream public features are frozen.',
        training='Commit to one public descriptor address per frame. Match typed current cues, a current literal, or a previous reply literal to one field. Query priority uses disagreeing public candidate values and uncertainty over their owners. Learn a binary field likelihood conditional on the source, with equal total weight per frame. Recenter logits to give the same public report marginal to every link.',
        evaluation='Score two prospective addresses: the frozen router address and the highest public descriptor priority. Change address only for an expected source-gain improvement strictly over .30, protecting the previous expected source gain. After one noisy report allow only a posterior margin newly crossing .25. All three baselines use the same address, public signals and start. A separate forced-witness arm tests factual source proposals at its sole address; never use that diagnostic to choose the primary address.',
        family=FAMILY, draws=500000,thresholds=prev.read(ranking.ROOT/'protocol.json')['thresholds']))
    records=list(prev.audit.records(args.inputs))
    assert roster==[list(r[0].original[0][0].key) for r in records]==[r['key'] for r in parents]
    heads=fit(records, parents)
    h, split, reader, _, fitted=prev.audit.training.inputs(args)
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    legacy=joblib.load(prev.old.ROOT/'models.joblib')
    vocab={s:set(v) for s,v in h[0][-1].items()}
    rows=[];diagnostics=Counter();forced=Counter()
    for rec,r in zip(records,parents,strict=True):
        frame,_,_,local=rec
        pub,past,turn=frame.original[0]
        k=r['rotation'];anchor=tuple(r['q']);q=anchor
        best,baseq=potential(rec,anchor)
        def alpha(q): return vocab.get(q[1],{()})
        truth=prev.base.run.base.prev.native.target(turn,pub)[1]
        starts=frame.original[2][2][True][1]
        saved=legacy[k]
        bound=0.
        old_options,old_gain=options(rec,baseq,ref,heads[k],alpha(q))
        selected=old_options
        diag=Counter()
        if best:
            prospect=best.address
            proposed,gain=options(rec,best,ref,heads[k],alpha(prospect))
            if prospect!=anchor and gain>.30:
                _,_,incumbent=prev.old.menu.proposals(frame,anchor,local,*saved[:2],alpha(anchor))
                bound=max(incumbent,old_gain)
            else:
                bound=old_gain
            if prospect!=anchor and gain>.30+bound:
                q=prospect;selected=proposed
            # A separate forced-address diagnostic observes its only field
            # strictly after the primary choice is committed.
            v=prev.base.run.base.prev.native.read_log(past,prospect)
            fd=impact(proposed,v,truth,starts)
            diag.update({'forced_'+key:value for key,value in fd.items()})
            forced.update(fd)
            diag['forced_address_differs']=int(anchor!=prospect)
            diag['witness_available']=1
        else:
            gain=0.
        sens=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
        if q==anchor:
            baseline=r['counts']
        else:
            rebuilt=prev.old.result_for(rec,q,{q:sens},h,fitted,reader,state,*saved[:2],vocab)
            baseline=rebuilt['counts']['full']
        cc,actual=add_branch(rec,q,selected,baseline,h,fitted,reader,state,sens,saved,alpha(q)) if selected else (baseline.copy(),{})
        diag.update(actual)
        diag['switched']=int(q!=anchor)
        assert cc['fixed_plan']==baseline['fixed_plan']
        for name,a in [('native_independent','rules_on_independent'),('native_trippy','trippy_mpnet')]:
            cc[name]=baseline[a]
        # For a possible address change the previous-policy counts have a
        # different alphabet. Keep their denominator explicit in the pairing.
        rows.append(dict(key=pub.key,q=q,anchor=anchor,witness=best.address if best else None,
            expected=gain,at_anchor=old_gain,protected_anchor=bound,alphabet=len(alpha(q)),
            endpoints=r['endpoints'],counts=cc,previous_at_anchor=r['counts']['candidate'],
            anchor_n=r['alphabet'],diagnostics=diag))
        diagnostics.update(diag)
    atomic_json(ROOT/'rows.json',rows)
    arms=(*ranking.ARMS,'native_independent','native_trippy','previous_candidate')
    units=[];values=[]
    for r in rows:
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        def score(ab,n):
            a,b=np.asarray(ab)
            return (3*n*a+b)/(4*n)
        values.append([*[score(r['counts'][name],r['alphabet']) for name in arms[:-1]],
                       score(r['previous_at_anchor'],r['anchor_n'])])
    results=prev.audit.stats.comparisons(units,np.array(values),dict(metrics=['state','copy_source'],controls=arms[1:]),FAMILY)
    atomic_json(ROOT/'scores.json',dict(outcomes=results,diagnostics=diagnostics,forced=forced,
        model=sha(ROOT/'heads.joblib'),rows=sha(ROOT/'rows.json'),training=sha(ROOT/'training.json'),
        protocol=sha(ROOT/'protocol.json')))
    print('Finished',len(rows),'rank_fit frames',dict(diagnostics),flush=True)


if __name__=='__main__':
    main()
