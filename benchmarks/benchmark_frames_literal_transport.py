"""Refit the source scorer and address policy after releasing coarse-only source allocations."""
from collections import Counter, defaultdict
from fractions import Fraction
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_json, atomic_binary, sha
from . import benchmark_frames_conditional_literals as prev
from . import edit_closure_frames_literal_transport as trans

prep, p, run = prev.prep, prev.p, prev.run
ROOT = prev.ROOT / "cross-class-source-fit"
FAMILY = prev.FAMILY + 256
ARMS = (*run.ARMS, "same_read_nested", "independent_joint_veto", "trippy_joint_veto",
        "response_oracle", "previous_policy")


def cases(rec, q, h, shared, base_weights):
    priors, assets, heads, orig, extra, association, _ = shared
    menu, ts, ds, fine = prev.designs(rec, q, priors, assets)
    pri = prep.prev.channel.base.owner.paired_priors(menu, heads[h][0])
    estimate = prep.prev.channel.base.estimates(ts, orig[h])
    more = prep.prev.channel.additional_estimates(ds, extra[h])
    for key, d in ds.items():
        i = key[1]
        prior = pri[i]
        public = np.asarray(priors[menu.pub.key, i]["p"])
        coarse, _ = prep.prev.association.instance(d, prior, estimate[key], more[key]).project(association[h])
        clean, nested = prev.literal.refine(d, coarse, prior, public, fine[i], base_weights[h])
        yield d, fine[i], clean, nested, prior, public, trans.features(fine[i], d)


def train(records, parents, shared, base_weights):
    assignments = run.prev.read(p.ROOT / "source-schedule.json")
    examples = defaultdict(list)
    for rec, r, s in zip(records, parents, assignments, strict=True):
        assert r["key"] == s["key"]
        q, h = tuple(s["q"]), r["rotation"]
        value, (_, refs) = p.old.single_cell(rec, q)
        entries = list(cases(rec, q, h, shared, base_weights))
        for d, fine, clean, _, _, _, x in entries:
            examples[h].append((clean, x, fine.noise, fine.field.column(value),
                                d.test.ids.index(refs[d.test.i]), 1. / len(entries)))
    return {k: trans.fit(entries) for k, entries in examples.items()}


def probes(rec, q, h, shared, base_weights, w):
    for d, fine, clean, nested, prior, public, x in cases(rec, q, h, shared, base_weights):
        adjusted = trans.adjust(clean, x, w)
        np.testing.assert_allclose(adjusted.sum(axis=0), clean.sum(axis=0), atol=1e-10)
        np.testing.assert_allclose(adjusted.sum(axis=(1, 2)), clean.sum(axis=(1, 2)), atol=1e-10)
        joint = .75 * adjusted + .25 * fine.noise[:, None, None] * clean.sum(axis=0)
        full = prep.prev.channel.posterior(SimpleNamespace(test=d.test, field=fine.field, noise=fine.noise),
                                           prior, public, adjusted, joint)
        yield d.test, full, nested


def nominate(rec, h, addresses, shared, base_weights, weights):
    result = []
    for arm in addresses:
        q = tuple(arm["q"])
        best = p.option(q)
        for t, full, _ in probes(rec, q, h, shared, base_weights, weights[h]):
            if full[2]["peak"] > .25 and (best["i"] is None or p.estimated_gain(full[2]) > p.estimated_gain(best)):
                best = dict(q=q, i=t.i, **full[2])
        result.append(best)
    return result


def execute(rec, row, arm, h, shared, base_weights, weights):
    priors, assets, heads, _, _, _, legacy = shared
    q, i = tuple(arm["q"]), arm["i"]
    menu = p.routing.search.FrameMenu(rec, assets, priors)
    opt, earlier, _, _ = prep.prev.channel.base.owner.evaluate_at(menu, q, heads[h], legacy[h])
    native = run.route.run_action(rec, row, opt, earlier, assets)
    counts = {a:np.array(native["counts"].get(a, native["counts"]["candidate"])) for a in ARMS}
    counts["independent_joint_veto"] = counts["rules_on_independent"].copy()
    counts["trippy_joint_veto"] = counts["trippy_mpnet"].copy()
    real, gold = p.old.single_cell(rec, q)
    audit = Counter()
    if i is not None:
        t, full, nested = next(a for a in probes(rec,q,h,shared,base_weights,weights[h]) if a[0].i == i)
        assert abs(p.estimated_gain(full[2]) - p.estimated_gain(arm)) < 1e-10
        alpha = assets[5].get(q[1], {()})
        decode = p.job.verifier.direct_decoder(rec, q, assets)
        for value in sorted(alpha | {real}):
            b = full[0].field.column(value)
            if max(full[0].delta[b], nested[0].delta[b]) <= .25:
                continue
            if i in earlier and earlier[i].delta[earlier[i].field.column(value)] > .25:
                continue
            before = decode(value, earlier)
            def hits(plan):
                return np.asarray(run.prev.audit.count(plan, q, value, gold)[0])
            def modify(name, new, old):
                counts[name] += np.outer([value == real, value in alpha], new-old)
            for a, (probe, joint, _) in [("candidate",full), ("same_read_nested",nested)]:
                if probe.delta[b] <= .25:
                    continue
                after = decode(value, {**earlier, i:probe})
                def decide(x,y):
                    return prep.prev.channel.base.choose_closed(joint[b], t, q, value, x, y)
                start, move = before["candidate"], after["candidate"]
                if (start[1][i] != t.ids[t.inc] or move[1][i] != probe.predicted[b]
                        or any(x != y for j,(x,y) in enumerate(zip(start[1],move[1],strict=True)) if j != i)):
                    move = start
                chosen = decide(start, move)
                modify(a,hits(chosen),hits(start))
                if value == real:
                    audit[a+"_factual_license"] += 1
                    delta = hits(chosen)[1] - hits(start)[1]
                    audit[a+"_corrected"] += int(delta > 0)
                    audit[a+"_regressed"] += int(delta < 0)
                if a != "candidate":
                    continue
                modify("response_oracle",np.maximum(hits(start),hits(move)),hits(start))
                for name,veto in [("rules_on_independent","independent_joint_veto"),("trippy_mpnet","trippy_joint_veto")]:
                    old = before[name]
                    if name == "trippy_mpnet":
                        refs = list(old[1])
                        refs[i] = int(probe.predicted[b])
                        proposal = old[0], refs
                    else:
                        proposal = after[name]
                    modify(name,hits(proposal),hits(old))
                    modify(veto,hits(decide(old,proposal)),hits(old))
    center = sum(bool(g) and g == priors[tuple(row["key"]),j]["start"] for j,g in enumerate(gold[1]))
    return dict(q=q, i=i, counts={a:c.tolist() for a,c in counts.items()}, n=native["n"],
                start=center, audit=audit)


def freeze_router(records, parents, schedule, shared, base_weights, weights):
    samples, logs = defaultdict(list), []
    for rec,r,s in zip(records,parents,schedule,strict=True):
        arms, j, k = s["fit"], s["j"], s["rotation"]
        if len(arms) < 2:
            continue
        out = execute(rec,r,arms[j],(k-1)%3,shared,base_weights,weights)
        f,u = out["counts"]["candidate"]
        reward = [Fraction(f[1])-out["start"], Fraction(u[1],out["n"])-out["start"]]
        logs.append(dict(key=s["key"], j=j, q=out["q"], counts=[f,u], n=out["n"], start=out["start"],
                         rewards=list(map(str,reward))))
        for b,y in zip(p.job.BRANCHES,reward,strict=True):
            samples[k,b].append((p.job.features(arms,b), (2 if j else -2)*(float(y)-arms[j][b+"_gain"])))
    models = {}
    for k in range(3):
        for b in p.job.BRANCHES:
            xs,ys = zip(*samples[(k+2)%3,b],strict=True)
            v = DictVectorizer()
            models[k,b] = v,Ridge(alpha=3.,solver="lsqr",tol=1e-10).fit(v.fit_transform(xs),ys)
    choices = []
    for s in schedule:
        arms,g = s["eval"],[]
        if len(arms) > 1:
            for b in p.job.BRANCHES:
                v,m = models[s["rotation"],b]
                g.append(float(arms[1][b+"_gain"]-arms[0][b+"_gain"]+m.predict(v.transform([p.job.features(arms,b)]))[0]))
        choices.append(dict(key=s["key"], chosen=int(bool(g) and .75*g[0]+.25*g[1] > .30), gains=g))
    atomic_json(ROOT/"route-training.json",logs)
    with atomic_binary(ROOT/"route.joblib",replace=False) as f:
        joblib.dump(models,f,compress=3)
    atomic_json(ROOT/"choices.json",dict(choices=choices, receipts={f:sha(ROOT/f) for f in
                ["protocol.json","source-fit.json","weights.joblib","route-training.json","route.joblib","schedule.json"]}))


def main(args):
    read = run.prev.read
    parents, shared = prep.load(args)
    source_lock = read(prev.ROOT/"frozen.json")
    assert sha(prev.ROOT/"models.joblib") == source_lock["weights"]
    base_weights = joblib.load(prev.ROOT/"models.joblib")
    old_lock = read(prep.ROOT/"choices.json")
    assert sha(prep.ROOT/"schedule.json") == old_lock["receipts"]["schedule.json"]
    schedule0 = read(prep.ROOT/"schedule.json")["entries"]
    protocol = dict(code=sha(__file__), model=sha(trans.__file__), inputs=sha(args.inputs), family=FAMILY,
        previous=sha(prev.ROOT/"frozen.json"), addresses=sha(prep.ROOT/"schedule.json"),
        source_assignment=sha(p.ROOT/"source-schedule.json"),
        design="New source odds may move mass across coarse categories; preserve original source/terminal "
        "and precise field margins. Fit the annotated-source conditional noisy log likelihood at one originally "
        "assigned training address per frame, including nulls. Rank the reference for each previously nominated "
        "address before reading. Refit routing on complete decoder corrections from one randomized address per "
        "eligible route-fit frame including zeros. Three separate dialogue roles; 25% replacement and "
        "source/state/route .25/.02/.30; 500000 paired dialogue draws. Same-start controls get shared evidence. "
        "All rows belong to rank_fit. Report primary, unchanged earlier route and forced alternative separately.")
    if not (ROOT/"protocol.json").exists():
        atomic_json(ROOT/"protocol.json",protocol)
    assert read(ROOT/"protocol.json") == protocol
    if not (ROOT/"source-fit.json").exists():
        fits = train(run.records_for_fit(args),parents,shared,base_weights)
        with atomic_binary(ROOT/"weights.joblib",replace=False) as f:
            joblib.dump({k:r[0] for k,r in fits.items()},f,compress=3)
        atomic_json(ROOT/"source-fit.json",dict(weights=sha(ROOT/"weights.joblib"), fits={k:r[1] for k,r in fits.items()}))
    assert sha(ROOT/"weights.joblib") == read(ROOT/"source-fit.json")["weights"]
    weights = joblib.load(ROOT/"weights.joblib")
    print("Source fit complete",read(ROOT/"source-fit.json")["fits"], flush=True)
    if not (ROOT/"schedule.json").exists():
        schedule = []
        for rec,s in zip(run.records_for_fit(args),schedule0,strict=True):
            k = s["rotation"]
            fit = nominate(rec,(k-1)%3,s["fit"],shared,base_weights,weights)
            evaluation = nominate(rec,(k+1)%3,s["evaluate"],shared,base_weights,weights)
            j = run.engine.random_index(tuple(s["key"]),"literal-transport-router-fit",len(fit))
            schedule.append(dict(key=s["key"],rotation=k,j=j,fit=fit,eval=evaluation))
        atomic_json(ROOT/"schedule.json",schedule)
    schedule = read(ROOT/"schedule.json")
    if not (ROOT/"choices.json").exists():
        freeze_router(run.records_for_fit(args),parents,schedule,shared,base_weights,weights)
    lock = read(ROOT/"choices.json")
    assert all(sha(ROOT/f) == s for f,s in lock["receipts"].items())
    print("Source and address policies frozen",flush=True)
    prior_report = read(prep.ROOT/"scores.json")
    assert sha(prep.ROOT/"rows.json") == prior_report["rows"]
    matrices, rows, units = defaultdict(list), [], []
    for rec,r,s,c,prior in zip(run.records_for_fit(args),parents,schedule,lock["choices"],read(prep.ROOT/"rows.json"),strict=True):
        assert r["key"] == s["key"] == c["key"] == prior["key"]
        outs = [execute(rec,r,a,(s["rotation"]+1)%3,shared,base_weights,weights) for a in s["eval"]]
        previous = prior["options"][prior["chosen"]]
        assert list(outs[prior["chosen"]]["q"]) == previous["q"]
        units.append(dict(key=[(r["key"][0],)],endpoints=r["endpoints"]))
        for panel,j in [("primary",c["chosen"]),("fixed_address",prior["chosen"]),("forced",len(outs)-1)]:
            out = outs[j]
            values = [run.engine.point(out["counts"][a],out["n"]) for a in ARMS[:-1]]
            matrices[panel].append([*values,run.engine.point(previous["counts"]["candidate"],previous["n"])])
        for out in outs:
            del out["counts"]["previous_policy"]
        rows.append(dict(key=r["key"],labels=r["endpoints"],chosen=c["chosen"],previous_address=prior["chosen"],options=outs))
    atomic_json(ROOT/"rows.json",rows)
    scores = {panel:run.prev.audit.stats.comparisons(units,np.array(data,float),
        dict(metrics=["state","copy_source"],controls=ARMS[1:]),FAMILY) for panel,data in matrices.items()}
    atomic_json(ROOT/"scores.json",dict(panels=scores, family=FAMILY, rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json")))


if __name__ == "__main__":
    main(prep.prev.prev.parser().parse_args())
