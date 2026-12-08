"""Freeze dialogue-disjoint source and routing heads before comparing registered one-read policies."""
from collections import Counter, defaultdict
from pathlib import Path

import joblib

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_unbound_quote as previous
from . import edit_closure_frames_episode_witness as model
from . import verify_frames_public_reference_prior as paired

trial = previous.trial
base = trial.base
ROOT = previous.ROOT / "earlier-offer"
FAMILY = previous.FAMILY + 256


def save(name, data):
    path = ROOT / name
    if path.exists():
        if trial.read(path) != data:
            raise ValueError(f"Frozen receipt disagrees: {name}")
    else:
        atomic_json(path, data)


def tables(rows, old):
    for name, choose in (("primary", lambda r: r["chosen"]), ("forced", lambda r: -1),
                         ("original", lambda r: 0)):
        def point(row, arm):
            if arm == "previous_policy":
                return paired.point(old[tuple(row["key"])], "candidate")
            return paired.point(row["options"][choose(row)], arm)
        arms = [*trial.ARMS, "native_independent", "native_trippy", "previous_policy"]
        yield name, paired.paired(rows, arms, point, FAMILY)


def main(args):
    parents, shared = base.prep.load(args)
    old = trial.read(previous.ROOT / "rows.json")
    prev_scores = trial.read(previous.ROOT / "scores.json")
    assert sha(previous.ROOT / "rows.json") == prev_scores["rows"]
    save("protocol.json", dict(code=sha(__file__), model=sha(model.__file__), parent=sha(previous.ROOT/"scores.json"),
         inherited=[sha(m.__file__) for m in (trial,trial.model,model.clause)], inputs=sha(args.inputs), family=FAMILY,
         design="Retrieve an earlier public offer via a current link or current mention, or via ellipsis in the "
         "preceding exchange. Identify offer owners by public write destination or unique creation, retain "
         "literal offer contents. Buy a different, semantically distinct field from that offer or its competitor. "
         "Exclude the latest wizard's directly announced address. Use the frozen MPNet, ranks and read thresholds "
         "0.02/0.25/0.30 and 25% replacement. Each arm gets one address. Rotate source/router/scoring by dialogue "
         "inside rank_fit only. Fit routing on randomized total correction reward, including all zeros. "
         "Report strict shared-evidence and unchanged native controls at the same purchased address."))
    records = list(base.run.records_for_fit(args))
    corpus = base.run.data.original(args.archive)
    menus = [model.from_record(base.run.study.design.public_record(rec), corpus, shared[0]) for rec in records]
    old_rows = {tuple(r["key"]): r["options"][r["chosen"]] for r in old}
    assert len(records) == len(old_rows) == len(parents) == 4129
    parts = defaultdict(set)
    for r in parents:
        parts[r["rotation"]].add(r["key"][0])
    assert set(parts) == {0, 1, 2} and len(set.union(*parts.values())) == sum(map(len,parts.values())) == 626
    if not (ROOT / "channels.joblib").exists():
        heads, allocations, outcomes = trial.source_fit(records, menus, parents)
        save("source-allocation.json",allocations)
        save("source-fit.json",outcomes)
        with atomic_binary(ROOT/"channels.joblib",replace=False) as f:
            joblib.dump(heads,f,compress=3)
    heads = joblib.load(ROOT/"channels.joblib")
    if not (ROOT/"choices.json").exists():
        schedule = []
        for rec, menu, r in zip(records, menus, parents, strict=True):
            key = tuple(r["key"])
            assert key == rec[0].original[0][0].key
            q = tuple(old_rows[key]["q"])
            k = r["rotation"]
            fit = trial.choices(rec,menu,q,(k-1)%3,shared,heads)
            ev = trial.choices(rec,menu,q,(k+1)%3,shared,heads)
            schedule.append(dict(key=r["key"],rotation=k,fit=fit,eval=ev,
                                 j=base.run.engine.random_index(key, trial.ROUTE_SALT,len(fit))))
        save("schedule.json",schedule)
        routers, rewards, choices = trial.route_fit(records,parents,menus,schedule,shared,heads)
        save("route-fit.json",rewards)
        with atomic_binary(ROOT/"routers.joblib") as f:
            joblib.dump(routers,f,compress=3)
        save("choices.json",dict(rows=choices,receipts={k:sha(ROOT/k) for k in
             ("protocol.json","source-allocation.json","source-fit.json","channels.joblib",
              "schedule.json","route-fit.json","routers.joblib")}))
    lock = trial.read(ROOT/"choices.json")
    assert all(sha(ROOT/k)==v for k,v in lock["receipts"].items())
    schedule = trial.read(ROOT/"schedule.json")
    print("Registered one-read alternatives", sum(len(s["eval"])>1 for s in schedule), flush=True)
    if not (ROOT/"rows.json").exists():
        rows = []
        for rec,r,s,menu,pick in zip(records,parents,schedule,menus,lock["rows"],strict=True):
            assert r["key"] == s["key"] == pick["key"]
            h = (r["rotation"]+1)%3
            options = []
            for arm in s["eval"]:
                o = trial.execute(rec,r,arm,menu,h,shared,heads)
                if arm["peak"] > .25:
                    native = trial.execute(rec,r,base.p.option(tuple(arm["q"])),{},h,shared,heads)
                else:
                    native = o
                for name,key in (("native_trippy","trippy_mpnet"),("native_independent","rules_on_independent")):
                    o["counts"][name] = native["counts"][key]
                options.append(o)
            rows.append(dict(key=r["key"],labels=r["endpoints"],chosen=pick["chosen"],options=options))
        save("rows.json",rows)
    rows = trial.read(ROOT/"rows.json")
    assert sum(r["labels"] for r in rows)==1868
    report = dict(tables(rows, old_rows))
    save("scores.json",dict(panels=report, family=FAMILY, rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json")))
    print({p:report[p]["copy_source"]["comparisons"]["trippy_mpnet"] for p in report},flush=True)


if __name__ == "__main__":
    main(base.prep.prev.prev.parser().parse_args())
