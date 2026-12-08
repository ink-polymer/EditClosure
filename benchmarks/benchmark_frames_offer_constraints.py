"""Cross-fit and score reference resolution by testing the user's description in possible field states."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import edit_closure_frames_offer_constraints as model

prev=model.previous
run,p,prep=prev.run,prev.p,prev.prep
ROOT=prev.ROOT/"offer-constraints"
FAMILY=11968+128
ARMS=(*run.ARMS,"source_off","field_only","independent_with_veto","trippy_with_veto","native_response_oracle")


def context(rec,h,shared):
    priors,assets,heads=shared[:3]
    return model.Context(rec,assets,priors,heads[h][0])


def train(records,parents,shared):
    assignments=run.prev.read(p.ROOT/"source-schedule.json")
    cases=defaultdict(list)
    for rec,r,s in zip(records,parents,assignments,strict=True):
        h=r["rotation"];q=tuple(s["q"])
        assert s["key"]==r["key"]
        ctx=context(rec,h,shared)
        if not ctx.specs:
            continue
        field,mass=ctx.field(q,shared[2][h][2])
        real,(_,refs)=p.old.single_cell(rec,q)
        for i,spec in enumerate(ctx.specs):
            info=shared[0][ctx.pub.key,i]
            ids=info["ids"];inc=ids.index(info["start"])
            x,_=model.features(ctx,q,field,i,ids,inc)
            cases[h].append((x,ctx.priors[i],mass,field.noise,ids.index(refs[i]),field.column(real),1./len(refs)))
    result={};stats={}
    for h,entries in cases.items():
        stats[h]={"source_labels":len(entries),"frames":round(sum(e[-1] for e in entries))}
        for name,width in [("candidate",entries[0][0].shape[-1]),("field_only",model.COMMON)]:
            result[h,name],stats[h][name]=model.Training(entries,width).fit()
    return result,stats


def propose(ctx,q,margin,w,details=False):
    arm=p.option(q)
    if q[1] not in ctx.fields:
        return arm,{},{}
    field,mass=ctx.field(q,margin)
    noisy=.75*mass+.25*field.noise
    valid=[];diagnosis={}
    for i,spec in enumerate(ctx.specs):
        if q[1] not in spec.fields:
            continue
        prior=ctx.priors[i]
        info=ctx.menu.priors[ctx.pub.key,i]
        ids=info["ids"];inc=ids.index(info["start"])
        x,touched=model.features(ctx,q,field,i,ids,inc)
        clean,before,post=model.table(prior,x[:,:,:len(w)],mass,field.noise,w)
        y=np.arange(len(mass));winner=post.argmax(axis=1)
        gap=post[y,winner]-post[:,inc]
        orig=np.asarray(info["p"])
        allow=(noisy>0)&(winner!=0)&(winner!=inc)&(gap>.25)&(touched[winner]|touched[inc])
        allow&=(orig[winner]-orig[inc]<=.25)&(prior[winner]-prior[inc]<=.25)&(before[winner]-before[inc]<=.25)
        # The observed cell must actually increase the clean odds of the
        # replacement over the incumbent compared with its preread mixture.
        allow&=clean[y,winner]*before[inc] > clean[:,inc]*before[winner]+1e-14
        delta=np.where(allow,gap,0.)
        probe=run.prev.identity.binary.Probe(field,ids,post,np.where(allow,np.asarray(ids)[winner],ids[inc]),delta)
        if details:
            diagnosis[i]=(probe,prior,before,clean,mass,touched,x)
        if allow.any():
            valid.append((i,probe,clean[y,winner]-clean[:,inc],before[winner]-before[inc]))
    if not valid:
        return arm,{},diagnosis
    best=np.argmax(np.stack([r[1].delta for r in valid]),axis=0)
    probes={};fc=fr=lc=lr=0.;peak=0.
    for j,(i,probe,hit,unif) in enumerate(valid):
        use=(best==j)&(probe.delta>.25)
        if not use.any():
            continue
        selected=np.where(use,probe.delta,0.)
        probes[i]=run.prev.identity.binary.Probe(field,probe.ids,probe.posterior,probe.predicted,selected)
        fc+=float(mass[use]@hit[use]);fr+=float(field.noise[use]@unif[use])
        lc+=float(mass[use].sum());lr+=float(field.noise[use].sum())
        peak=max(peak,float(selected.max()))
    assert np.all(np.sum([b.delta>.25 for b in probes.values()],axis=0)<=1)
    assert abs(sum(noisy@b.delta for b in probes.values())-.75*fc-.25*fr)<1e-9
    arm.update(clean_gain=fc,noise_gain=fr,clean_licenses=lc,noise_licenses=lr,peak=peak,links=len(probes))
    return arm,probes,diagnosis


def nominate(rec,anchor,h,shared,weights):
    ctx=context(rec,h,shared);arms={anchor:p.option(anchor)}
    for q in ctx.pub.menu:
        if q[1] in ctx.fields:
            a=propose(ctx,q,shared[2][h][2],weights[h,"candidate"])[0]
            if q==anchor or a["peak"]>.25:
                arms[q]=a
    alt=[q for q in arms if q!=anchor]
    return [arms[anchor]]+([arms[min(alt,key=lambda q:(-p.estimated_gain(arms[q]),q))]] if alt else [])


def execute(rec,row,arm,h,shared,weights):
    q=tuple(arm["q"]);ctx=context(rec,h,shared);assets=shared[1]
    opt,legacy,_,_=prep.prev.channel.base.owner.evaluate_at(ctx.menu,q,shared[2][h],shared[-1][h])
    initial=run.route.run_action(rec,row,opt,legacy,assets)
    counts={a:np.array(initial["counts"].get(a,initial["counts"]["candidate"])) for a in ARMS}
    for control,equal in [("rules_on_independent","independent_with_veto"),("trippy_mpnet","trippy_with_veto")]:
        counts[equal]=counts[control].copy()
    real,gold=p.old.single_cell(rec,q)
    center=sum(bool(g) and g==shared[0][ctx.pub.key,i]["start"] for i,g in enumerate(gold[1]))
    audits=Counter();selected={}
    for name in ("candidate","field_only"):
        actual,probes,_=propose(ctx,q,shared[2][h][2],weights[h,name])
        if name=="candidate":
            assert abs(p.estimated_gain(actual)-p.estimated_gain(arm))<1e-10
        if probes:
            selected[name]=probes
    if selected:
        decode=p.job.verifier.direct_decoder(rec,q,assets)
        alphabet=assets[5].get(q[1],{()})
        for value in sorted(alphabet|{real}):
            active={}
            for name,probes in selected.items():
                for i,probe in probes.items():
                    b=probe.field.column(value)
                    if probe.delta[b]>.25 and not (i in legacy and legacy[i].delta[legacy[i].field.column(value)]>.25):
                        assert name not in active
                        active[name]=(i,probe,b)
            if not active:
                continue
            before=decode(value,legacy)
            def hits(plan):
                return np.array(run.prev.audit.count(plan,q,value,gold)[0])
            def add(name,new,old):
                counts[name]+=np.outer([value==real,value in alphabet],new-old)
            for name,(i,probe,b) in active.items():
                after=decode(value,{**legacy,i:probe})
                start,move=before["candidate"],after["candidate"]
                allowed=(start[1][i]==shared[0][ctx.pub.key,i]["start"] and move[1][i]==probe.predicted[b] and
                         all(x==y for j,(x,y) in enumerate(zip(start[1],move[1],strict=True)) if j!=i))
                choice=move if allowed else start
                add(name,hits(choice),hits(start))
                if value==real:
                    audits[name+"_factual_licenses"]+=1
                    diff=hits(choice)[1]-hits(start)[1]
                    audits[name+"_factual_corrections"]+=int(diff>0)
                    audits[name+"_factual_errors"]+=int(diff<0)
                if name!="candidate":
                    continue
                add("native_response_oracle",np.maximum(hits(start),hits(choice)),hits(start))
                for a,equal in [("rules_on_independent","independent_with_veto"),("trippy_mpnet","trippy_with_veto")]:
                    base=before[a]
                    if a=="trippy_mpnet":
                        refs=list(base[1]);refs[i]=int(probe.predicted[b]);new=base[0],refs
                    else:
                        new=after[a]
                    pb=probe.posterior[b];ids=probe.ids
                    keep=new if pb[ids.index(new[1][i])]>pb[ids.index(base[1][i])] else base
                    add(a,hits(new),hits(base));add(equal,hits(keep),hits(base))
    return dict(q=q,n=initial["n"],counts={a:c.tolist() for a,c in counts.items()},start=center,audit=audits)


def fit_route(records,parents,schedule,shared,w):
    data=defaultdict(list);logs=[]
    for rec,r,s in zip(records,parents,schedule,strict=True):
        arms=s["fit"];j=s["j"];k=s["rotation"]
        if len(arms)==1:
            continue
        out=execute(rec,r,arms[j],(k-1)%3,shared,w);f,u=out["counts"]["candidate"]
        y=[Fraction(f[1])-out["start"],Fraction(u[1],out["n"])-out["start"]]
        logs.append(dict(key=r["key"],j=j,q=out["q"],n=out["n"],counts=[f,u],start=out["start"],rewards=list(map(str,y))))
        for b,v in zip(p.job.BRANCHES,y,strict=True):
            data[k,b].append((p.job.features(arms,b),(2 if j else -2)*(float(v)-arms[j][b+"_gain"])))
    heads={}
    for k in range(3):
        for b in p.job.BRANCHES:
            if data[(k+2)%3,b]:
                x,y=zip(*data[(k+2)%3,b],strict=True);vec=DictVectorizer()
                heads[k,b]=vec,Ridge(alpha=3.,solver="lsqr",tol=1e-10).fit(vec.fit_transform(x),y)
    choices=[]
    for s in schedule:
        a=s["eval"];k=s["rotation"];g=[]
        if len(a)>1 and (k,"clean") in heads:
            for b in p.job.BRANCHES:
                vec,m=heads[k,b]
                g.append(float(a[1][b+"_gain"]-a[0][b+"_gain"]+m.predict(vec.transform([p.job.features(a,b)]))[0]))
        choices.append(dict(key=s["key"],chosen=int(bool(g) and .75*g[0]+.25*g[1]>.30),gains=g))
    atomic_json(ROOT/"route-training.json",logs)
    with atomic_binary(ROOT/"routers.joblib",replace=False) as f:
        joblib.dump(heads,f,compress=3)
    atomic_json(ROOT/"choices.json",dict(choices=choices,receipts={f:sha(ROOT/f) for f in [
        "protocol.json","weights.joblib","source-fit.json","schedule.json","route-training.json","routers.joblib"]}))


def main(args):
    read=run.prev.read
    parents,shared=prep.load(args)
    pr=read(prev.ROOT/"scores.json")
    assert sha(prev.ROOT/"rows.json")==pr["rows"]
    protocol=dict(code=sha(__file__),model=sha(model.__file__),source=sha(p.ROOT/"source-schedule.json"),
        inputs=sha(args.inputs),parent=sha(prev.ROOT/"scores.json"),family=FAMILY,
        design="Original MPNet and original rank_fit dialogues. Only public reference stubs and current/preceding "
        "texts, resident typed values and versioned public writes. Substitute one prospective historical field into "
        "its owner and explicitly linked snapshots in each possible clean world. Fit P(reference | world, public "
        "description) with a softmax over all legal source identities. Match multiple public constraints, tie sets "
        "and comparative extrema. Integrate all worlds before the read and model one 25% uniform replacement. "
        "Both frozen input priors and the new world-averaged margin must be <=.25 against incumbent, while the "
        "noisy MAP gap must be >.25 and physically touch winner or incumbent. At most one new reference move per "
        "return. Shared native state and .02 guard. Compare field-only ablation fitted on identical labels, same "
        "address without new evidence, original baselines with same observation, and two additional baselines "
        "given source veto. Reuse original source training one-address allocation; randomize one read for route "
        "fitting and regress net source corrections of complete decoder. Three separate dialogue roles. "
        "Alternative among all public fields addressed by a reference description; select primary only above "
        ".30. No outer test; 500000 paired dialogue bootstrap resamples and cumulative family correction.")
    if not (ROOT/"protocol.json").exists():
        atomic_json(ROOT/"protocol.json",protocol)
    assert read(ROOT/"protocol.json")==protocol
    if not (ROOT/"weights.joblib").exists():
        w,stats=train(run.records_for_fit(args),parents,shared)
        with atomic_binary(ROOT/"weights.joblib",replace=False) as f:
            joblib.dump(w,f,compress=3)
        atomic_json(ROOT/"source-fit.json",stats)
    weights=joblib.load(ROOT/"weights.joblib")
    print("Source models fitted",read(ROOT/"source-fit.json"),flush=True)
    if not (ROOT/"schedule.json").exists():
        sched=[]
        for rec,r in zip(run.records_for_fit(args),parents,strict=True):
            k=r["rotation"];q=tuple(r["q"])
            fit=nominate(rec,q,(k-1)%3,shared,weights);ev=nominate(rec,q,(k+1)%3,shared,weights)
            j=run.engine.random_index(tuple(r["key"]),"published-constraints-one-address",len(fit))
            sched.append(dict(key=r["key"],rotation=k,j=j,fit=fit,eval=ev))
        atomic_json(ROOT/"schedule.json",sched)
    schedule=read(ROOT/"schedule.json")
    if not (ROOT/"choices.json").exists():
        fit_route(run.records_for_fit(args),parents,schedule,shared,weights)
    lock=read(ROOT/"choices.json")
    assert all(sha(ROOT/f)==v for f,v in lock["receipts"].items())
    print("Source and router frozen",flush=True)
    rows=[];mats=defaultdict(list);units=[]
    for rec,r,s,c,old in zip(run.records_for_fit(args),parents,schedule,lock["choices"],read(prev.ROOT/"rows.json"),strict=True):
        assert r["key"]==s["key"]==c["key"]==old["key"]
        k=s["rotation"];outs=[execute(rec,r,a,(k+1)%3,shared,weights) for a in s["eval"]]
        past=old["options"][old["chosen"]]
        for panel,idx in [("primary",c["chosen"]),("forced",len(outs)-1),("original_address",0)]:
            out=outs[idx]
            mats[panel].append([*[run.engine.point(out["counts"][a],out["n"]) for a in ARMS],
                                run.engine.point(past["counts"]["candidate"],past["n"])])
        units.append(dict(key=[(r["key"][0],)],endpoints=r["endpoints"]))
        rows.append(dict(key=r["key"],labels=r["endpoints"],chosen=c["chosen"],options=outs))
    atomic_json(ROOT/"rows.json",rows)
    rule=dict(metrics=["state","copy_source"],controls=[*ARMS[1:],"previous_policy"])
    res={k:run.prev.audit.stats.comparisons(units,np.array(mat,float),rule,FAMILY) for k,mat in mats.items()}
    atomic_json(ROOT/"scores.json",dict(panels=res,rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json"),family=FAMILY))


if __name__=="__main__":
    main(prep.prev.prev.parser().parse_args())
