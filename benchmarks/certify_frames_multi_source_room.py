"""Propagate one noisy witness to every directly compatible true reference, on the fixed native scores."""
from fractions import Fraction

from experiments.io import sha
from . import certify_frames_shared_read as limits

run=limits.run;trial=run.trial;base=run.base


def cap(f,u,n,den,options):
    base_value=(3*f+Fraction(u,n))/4
    return max([base_value]+[(3*min(den,f+o["clean"])+min(den,Fraction(u,n)+Fraction(o["noisy"])))/4
                            for o in options])


def main():
    read=trial.read
    scope=read(run.ROOT/"multi-source-room.json");old=read(run.prev.ROOT/"rows.json")
    assert scope["parent"]==sha(run.ROOT/"scores.json")
    assert sha(run.prev.ROOT/"rows.json")==read(run.prev.ROOT/"scores.json")["rows"]
    lookup={tuple(row["key"]):row["candidates"] for row in scope["details"]}
    units=[];results={a:[] for a in base.run.ARMS[1:]};room=Fraction()
    for row in old:
        o=row["options"][row["chosen"]];c=o["counts"]["candidate"]
        v=cap(c[0][1],c[1][1],o["n"],row["labels"],lookup.get(tuple(row["key"]),[]))
        room+=v-run.prev.past.paired.point(o,"candidate")[1]
        units.append(dict(key=[(row["key"][0],)],endpoints=row["labels"]))
        for a in results:results[a].append(v-run.prev.past.paired.point(o,a)[1])
    family=run.FAMILY+384
    tab={k:dict(**limits.interval(units,ds,family),**limits.certify(units,ds,family)) for k,ds in results.items()}
    run.save("multi-source-ceiling.json",dict(model=sha(__file__),room=sha(run.ROOT/"multi-source-room.json"),
        native=sha(run.prev.ROOT/"rows.json"),family=family,comparisons=tab,upper_extra_source_hits=str(room),
        scope="Optimistic incremental mechanism-only envelope with native scores frozen. Any unranked "
        "offer-witness address is available. The clean branch may simultaneously recover every true named "
        "reference; each possible uniform replacement is shared across all positions. Candidate alone "
        "receives free correct repairs. Baseline predictions, costs and native decoder outputs are fixed."))
    print(tab,flush=True)


if __name__=="__main__":main()
