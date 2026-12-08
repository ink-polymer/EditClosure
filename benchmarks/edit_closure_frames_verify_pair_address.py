"""Nominate a single historical address that can corroborate a pre-read source prediction."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from . import audit_frames_clean_marginal as ceiling
from . import benchmark_frames_joint_references as trial

job,run,model=trial.job,trial.run,trial.model


@dataclass
class Alternative:
    position: int
    target: int
    old: int
    prior: np.ndarray
    original: np.ndarray


def alternatives(pairs,priors,key,weights):
    result=[]
    for pair in pairs:
        joint=model.probabilities(pair,weights,True)
        for i,p in zip(pair.positions,(joint.sum(axis=1),joint.sum(axis=0)),strict=True):
            row=priors[key,i]
            y=int(p.argmax()); start=pair.ids.index(row['start'])
            if y!=start and pair.ids[y]:
                result.append(Alternative(i,pair.ids[y],start,p,np.asarray(row['p'])))
    return result


def inspect(option,probes,design,targets,marginal_head):
    field,x,offset=design
    h=softmax(offset+x@marginal_head)
    mass=.75*h+.25*field.noise
    eligible={}
    feasible_mass=clean_net=clean_hit=0.
    for alt in targets:
        i=alt.position
        t=option['tests'].get(i)
        if t is None: continue
        y=t['ids'].index(alt.target)
        inc=alt.old
        supported=t['allowed'][y]
        if not supported.any(): continue
        p=alt.prior
        possible=np.array([bool(ok and alt.original[y]-alt.original[inc]<=.25 and
            ceiling.can_rank(p,y,inc,hm,nm)) for ok,hm,nm in zip(supported,h,field.noise,strict=True)])
        b=probes[i]
        pass_gate=(b.predicted==alt.target)&(b.delta>.25)
        assert np.all(~pass_gate|possible)
        # Remove the independent replacement contribution to count clean, supported net corrections.
        clean_diff=(mass*(b.posterior[:,y]-b.posterior[:,inc])-.25*field.noise*(p[y]-p[inc]))/.75
        clean_net+=float(clean_diff[pass_gate].sum())
        clean_hit+=float(h[pass_gate].sum())
        feasible_mass+=float(h[possible].sum())
        eligible[i]=dict(support=supported,possible=possible,licensed=pass_gate)
    priority=(clean_net,clean_hit,feasible_mass)
    return eligible,priority


class FrameMenu:
    def __init__(self,rec,assets,priors):
        self.rec=rec
        self.assets=assets
        self.priors=priors
        self.pub,self.local,self.ledger=job.public(rec)
        self.pairs=model.pairs(self.pub,self.local,priors)
        slots={slot for _,slot in self.pub.menu}
        self.tables={s:run.model.catalog(self.pub,self.ledger,s)[1] for s in slots} if self.pairs else {}
        self.cache={}

    def at(self,q):
        if q not in self.cache:
            # The frozen option constructor always returns its requested address first.
            opt=run.model.options(self.rec,q,self.assets,self.priors)[0]
            assert opt['q']==q
            design=job.model.report_design(self.pub,self.local,opt,self.assets,self.ledger)
            self.cache[q]=opt,design
        return self.cache[q]

    def nominate(self,anchor,pair_weights,writer,marginal):
        targets=alternatives(self.pairs,self.priors,self.pub.key,pair_weights)
        summary={t.position:dict(target=t.target,prior_gap=float(t.prior.max()-t.prior[t.old]),
                    checked=0,support=0,possible=0,licensed=0) for t in targets}
        def evaluate(q):
            opt,d=self.at(q)
            probes,stats=model.propose(opt,self.pairs,pair_weights,writer,d,marginal,True)
            marks,score=inspect(opt,probes,d,targets,marginal)
            for t in targets:
                z=summary[t.position];z['checked']+=1
                if t.position in marks:
                    for name,values in marks[t.position].items():
                        z[name]+=int(values.any())
            return dict(q=q,**stats,target_net=score[0],target_hit=score[1],reachable=score[2]),score
        base,_=evaluate(anchor)
        best=None
        for q in sorted(self.pub.menu) if targets else ():
            if q==anchor: continue
            # No writer can ground a target when no report of this slot names it.
            support=self.tables[q[1]]
            if not any(any(t.target in ids for ids in support.values()) for t in targets):
                continue
            a,score=evaluate(q)
            if a['reachable']>0 and (best is None or score>best[1]):
                best=a,score
        return [base,best[0]] if best else [base],summary


def observed_flags(menu,q,head,marginal,writer,value):
    pair_weights=head
    targets=alternatives(menu.pairs,menu.priors,menu.pub.key,pair_weights)
    opt,d=menu.at(q)
    probes,stats=model.propose(opt,menu.pairs,pair_weights,writer,d,marginal,True)
    flags,_=inspect(opt,probes,d,targets,marginal)
    iy=d[0].column(value)
    return probes,{i:{k:bool(v[iy]) for k,v in flags.get(i,{}).items()} for i in [t.position for t in targets]},stats
