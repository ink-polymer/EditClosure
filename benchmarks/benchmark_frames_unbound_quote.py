"""Freeze unbound-clause ownership tests and compare single-read address policies."""
from collections import Counter,defaultdict
import joblib
import numpy as np

from experiments.io import atomic_binary,atomic_json,sha
from . import benchmark_frames_antecedent_field as trial
from . import edit_closure_frames_unbound_quote as model

base=trial.base
read=trial.read
ROOT=trial.ROOT/"unbound-clause"
FAMILY=trial.FAMILY+128


def main(args):
    parents,shared=base.prep.load(args)
    reference=read(trial.ex.ROOT/"rows.json");parentscores=read(trial.ROOT/"scores.json")
    assert sha(trial.ROOT/"rows.json")==parentscores["rows"]
    protocol=dict(model=sha(model.__file__),runner=sha(__file__),upstream_runner=sha(trial.__file__),
        upstream_model=sha(trial.model.__file__),source=sha(args.inputs),previous=sha(trial.ROOT/"scores.json"),
        family=FAMILY,design="rank_fit only. Pick an antecedent clause from previous public wizard text based on "
        "ordinal, exact attribute, ordered plural, extremum or singular demonstrative. Parse typed constraints "
        "and public literals without using previous oracle reference ids. Unlike the assigned-list model, the "
        "clause has no known owner. Test all feasible non-incumbent source identities at their own or incumbent "
        "address. Exclude the exact cells to which the preceding wizard explicitly wrote. An ambiguous, absent "
        "or unknown response never licenses a change. Reuse the same conditional three-class source fit, 3-role "
        "dialogue rotation, randomized net-correction router, protected native starts, original MPNet, one read, "
        "0.02/0.25/0.30 gates and 25% uniform noise. Freeze all choices before any comparison. Same field and "
        "return for all live baselines. Report forced alternatives and the source-acceptance oracle separately.")
    if not (ROOT/"protocol.json").exists():atomic_json(ROOT/"protocol.json",protocol)
    assert read(ROOT/"protocol.json")==protocol
    records=list(base.run.records_for_fit(args));corpus=base.run.data.original(args.archive)
    tests=[model.candidates(rec,corpus,shared[0]) for rec in records]
    if not (ROOT/"channels.joblib").exists():
        source,alloc,log=trial.source_fit(records,tests,parents)
        atomic_json(ROOT/"source-allocation.json",alloc);atomic_json(ROOT/"source-fit.json",log)
        with atomic_binary(ROOT/"channels.joblib",replace=False) as f:
            joblib.dump(source,f,compress=3)
    source=joblib.load(ROOT/"channels.joblib")
    if not (ROOT/"choices.json").exists():
        schedule=[]
        for rec,m,r,past in zip(records,tests,parents,reference,strict=True):
            assert r["key"]==past["key"]
            k=r["rotation"];q=tuple(past["q"])
            fit=trial.choices(rec,m,q,(k-1)%3,shared,source);ev=trial.choices(rec,m,q,(k+1)%3,shared,source)
            idx=base.run.engine.random_index(tuple(r["key"]),trial.ROUTE_SALT,len(fit))
            schedule.append(dict(key=r["key"],rotation=k,fit=fit,eval=ev,j=idx))
        atomic_json(ROOT/"schedule.json",schedule)
        routers,rewards,picked=trial.route_fit(records,parents,tests,schedule,shared,source)
        atomic_json(ROOT/"route-fit.json",rewards)
        with atomic_binary(ROOT/"routers.joblib",replace=False) as f:
            joblib.dump(routers,f,compress=3)
        atomic_json(ROOT/"choices.json",dict(rows=picked,receipts={f:sha(ROOT/f) for f in (
            "protocol.json","channels.joblib","source-allocation.json","source-fit.json","schedule.json","route-fit.json","routers.joblib")}))
    lock=read(ROOT/"choices.json");schedule=read(ROOT/"schedule.json")
    assert all(sha(ROOT/f)==v for f,v in lock["receipts"].items())
    print("Frozen opportunities",sum(len(s["eval"])==2 for s in schedule),flush=True)
    if not (ROOT/"rows.json").exists():
        rows=[]
        for rec,r,s,menu,pick in zip(records,parents,schedule,tests,lock["rows"],strict=True):
            assert r["key"]==pick["key"]==s["key"]
            opts=[trial.execute(rec,r,a,menu,(r["rotation"]+1)%3,shared,source) for a in s["eval"]]
            rows.append(dict(key=r["key"],labels=r["endpoints"],chosen=pick["chosen"],options=opts))
        atomic_json(ROOT/"rows.json",rows)
    rows=read(ROOT/"rows.json");others=read(trial.ROOT/"rows.json")
    panels={}
    for name in ("primary","forced","original"):
        vals=[];units=[];flags=Counter()
        for r,old in zip(rows,others,strict=True):
            assert r["key"]==old["key"]
            idx=r["chosen"] if name=="primary" else -1 if name=="forced" else 0
            o=r["options"][idx];prev=old["options"][old["chosen"]]
            vals.append([*[base.run.engine.point(o["counts"][a],o["n"]) for a in trial.ARMS],
                         base.run.engine.point(prev["counts"]["candidate"],prev["n"])])
            units.append(dict(key=[(r["key"][0],)],endpoints=r["labels"]));flags.update(o["flags"])
        panels[name]=dict(comparisons=base.run.prev.audit.stats.comparisons(units,np.asarray(vals,float),
             dict(metrics=["state","copy_source"],controls=[*trial.ARMS[1:],"previous_policy"]),FAMILY),flags=flags)
    atomic_json(ROOT/"scores.json",dict(panels=panels,family=FAMILY,rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json")))
    print({name:v["flags"] for name,v in panels.items()},flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
