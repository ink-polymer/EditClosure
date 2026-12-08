"""Ground references against alternative offers after substituting one possible field value."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import audit_edit_closure_frames_typed_mentions as typed
from . import edit_closure_frames_referring as referring
from . import benchmark_frames_literal_transport as previous


@lru_cache(maxsize=8192)
def words(value):
    neg, raw = json.loads(value)
    if neg or not isinstance(raw, (str, int, float)) or str(raw).startswith("$") or str(raw) == "-1":
        return ""
    return " ".join(re.findall(r"[a-z0-9]+", str(raw).casefold()))


@lru_cache(maxsize=8192)
def numeric(value):
    neg, raw = json.loads(value)
    if neg:
        return None
    try:
        return float(str(raw).replace(",", "").strip())
    except ValueError:
        return None


@lru_cache(maxsize=32768)
def close_name(a, b):
    if a == b:
        return bool(a)
    # A single transposition is common in typed place names. Keep short or
    # numeric identifiers exact, so floor/room numbers cannot match accidentally.
    if len(a) < 5 or len(a) != len(b) or not any(c.isalpha() for c in a):
        return False
    diffs = [j for j,(l,r) in enumerate(zip(a,b,strict=True)) if l!=r]
    return len(diffs)==2 and diffs[1]==diffs[0]+1 and a[diffs[0]]==b[diffs[1]] and a[diffs[1]]==b[diffs[0]]


COMPARISONS = (*referring.COMPARE,
    ("gst_rating",1,r"\b(?:best|higher|highest|better)[ -]+(?:guest |user )?(?:reviews?|ratings?|rated)\b"),
    ("price",-1,r"\b(?:cheaper|cheapest|least expensive|more affordable)\b"),
    ("price",1,r"\b(?:most expensive|pricier)\b"))
NAMES = {"name","dst_city","or_city","seat","room"}
COMPARATIVE_WORDS = {"cheapest","cheaper","less expensive","more expensive","most expensive","longer","shorter",
                     "higher","highest","better","best"}


@dataclass
class Description:
    exact: dict
    typed: dict
    extremes: dict
    act: str

    @property
    def fields(self):
        return self.exact.keys() | self.typed.keys() | self.extremes.keys()


def descriptions(pub):
    text = " " + " ".join(re.findall(r"[a-z0-9]+", pub.text.casefold())) + " "
    by_slot = defaultdict(set)
    for bank in pub.bank.values():
        for slot in NAMES & bank.keys():
            for token in bank[slot]:
                name=words(token)
                if len(name)>2 and " "+name+" " in text:
                    by_slot[slot].add(token)
    typed_current = defaultdict(set)
    for test in typed.extract(pub.text):
        typed_current[test[0]].add(test)
    result=[]
    for link in pub.links:
        specific={s:{v for v in values if words(v) and words(v) not in COMPARATIVE_WORDS}
                  for s,values in link.cues.items()}
        exact={s:v for s,v in specific.items() if v}
        # A plural turn can describe different offers per reference. Never
        # assign another reference's attributes to this named source.
        attach=len(pub.links)==1 or all(not ref.cues for ref in pub.links)
        if attach:
            for s,v in by_slot.items():
                if len(v)==1 and s not in exact:
                    exact[s]=v
        numeric_cues={s:tests for s,tests in typed_current.items() if attach and s not in exact}
        extreme={s:sign for s,sign,pattern in COMPARISONS if re.search(pattern,pub.text,re.I)}
        # "Which of the three-star packages is cheaper?" identifies several
        # sources by class; the requested comparison is the answer, not the referent.
        if link.action=="request_compare":
            extreme={}
        result.append(Description(exact,numeric_cues,extreme,link.action))
    return result


def compares(desc, slot, value):
    if not value:
        return 0
    cues=desc.exact.get(slot,())
    if cues:
        hit=bool(set(value)&cues) or (slot in NAMES and any(
            close_name(words(left),words(right)) for left in value for right in cues))
        return 1 if hit else -1
    tests=desc.typed.get(slot,())
    return (1 if any(typed.matches(t,value) for t in tests) else -1) if tests else 0


class Context:
    def __init__(self, rec, assets, priors, pair_head):
        menu=previous.p.routing.search.FrameMenu(rec,assets,priors)
        self.menu=menu
        self.pub=menu.pub
        self.specs=descriptions(menu.pub)
        self.priors=previous.prep.prev.channel.base.owner.paired_priors(menu,pair_head)
        self.fields=set().union(*(spec.fields for spec in self.specs))
        self.cells={}
        self.occurrences=Counter()
        for source in menu.pub.frames:
            for slot in self.fields:
                witness=menu.ledger.at(source,slot,menu.pub.key[1]-1)
                val=witness.value if witness else menu.pub.bank.get(source,{}).get(slot,())
                self.cells[source,slot]=val
                self.occurrences[slot,val]+=1

    def field(self, q, margin_weights):
        field, x, logh = previous.p.job.model.report_design(
            self.pub,self.menu.local,dict(q=q,tests={}),self.menu.assets,self.menu.ledger)
        return field,softmax(logh+x@margin_weights)

    def connected(self, ids, q):
        owner,slot=q
        t=self.pub.key[1]-1
        event=self.menu.ledger.at(owner,slot,t)
        return np.array([g==owner or bool(g and event and self.menu.ledger.at(g,slot,t)==event) for g in ids])


def features(ctx, q, field, i, ids, inc):
    desc=ctx.specs[i]
    slot=q[1]
    n=len(ids);k=len(field.values);connected=ctx.connected(ids,q)
    hits=np.zeros((k,n));misses=np.zeros_like(hits);local=np.zeros_like(hits)
    for s in desc.exact.keys()|desc.typed.keys():
        resident=np.array([compares(desc,s,ctx.cells.get((g,s))) for g in ids])
        evidence=np.broadcast_to(resident,(k,n)).copy()
        if s==slot:
            report=np.array([compares(desc,s,v) for v in field.values])
            evidence[:,connected]=report[:,None]
            local=evidence
        hits+=evidence>0;misses+=evidence<0
    num=len(desc.exact.keys()|desc.typed.keys())
    valid=np.array(ids)!=0
    exact=(hits==num)&(num>0)&valid
    compatible=(misses==0)&(hits>0)&valid
    scope=(misses==0)&valid
    unique=exact & (exact.sum(axis=1,keepdims=True)==1)
    rank=np.zeros_like(hits);ties=np.zeros_like(hits)
    for s,sgn in desc.extremes.items():
        def scalar(v):
            numbers={number for token in v or () if (number:=numeric(token)) is not None}
            return numbers.pop() if len(numbers)==1 else np.nan
        resident=np.array([scalar(ctx.cells.get((g,s))) for g in ids])
        vals=np.broadcast_to(resident,(k,n)).copy()
        if s==slot:
            vals[:,connected]=np.array([scalar(v) for v in field.values])[:,None]
        eligible=scope & np.isfinite(vals)
        best=np.max(np.where(eligible,sgn*vals,-np.inf),axis=1,keepdims=True)
        winners=eligible & (sgn*vals==best) & (eligible.sum(axis=1,keepdims=True)>=2)
        rank+=winners;ties+=winners/np.maximum(1,winners.sum(axis=1,keepdims=True))
    breadth=1/np.maximum(1,exact.sum(axis=1,keepdims=True))
    previous_text=" "+" ".join(re.findall(r"[a-z0-9]+",ctx.pub.previous_text))+" "
    mentioned=[]
    for g in ids:
        tokens={words(v) for s,vs in ctx.pub.bank.get(g,{}).items() if s in NAMES for v in vs}
        mentioned.append(any(len(v)>2 and " "+v+" " in previous_text for v in tokens))
    last=np.broadcast_to(np.array(mentioned),(k,n))
    order=np.broadcast_to(np.array([1/(1+ctx.pub.key[1]-ctx.pub.created[g]) if g else 0 for g in ids]),(k,n))
    null=np.broadcast_to(~valid,(k,n))
    sim=np.broadcast_to([ctx.pub.similarity.get(g,0.) for g in ids],(k,n))
    active=np.broadcast_to(np.arange(n)==inc,(k,n))
    # The local arm sees the purchased field and public discourse context;
    # the full arm additionally reasons about competing descriptions as sets.
    common=np.stack([local>0,local<0,last,order,null,sim,active,(local>0)*last,(local<0)*active],axis=-1)
    group=np.stack([hits,misses,exact,compatible,unique,exact*breadth,rank,ties,exact*last,exact*sim,
                    compatible*order,(local>0)*exact,(local<0)*(hits>0),rank*(hits>0),
                    (desc.act=="request_compare")*compatible,(desc.act=="switch_frame")*unique],axis=-1)
    return np.concatenate((common,group),axis=2),connected


COMMON=9


def table(prior, x, h, noise, weight):
    clean=softmax(np.log(prior)[None,:]+x@weight,axis=1)
    before=h@clean
    joint=.75*h[:,None]*clean+.25*noise[:,None]*before
    mass=joint.sum(axis=1)
    post=np.divide(joint,mass[:,None],out=np.tile(before,(len(h),1)),where=mass[:,None]>0)
    return clean,before,post


class Training:
    def __init__(self, cases, width):
        blocks=[];offset=[];targets=[];clean=[];uniform=[];labels=[];weights=[];sizes=[];cols=[]
        for x,p,h,nu,g,v,w in cases:
            k,n=x.shape[:2]
            blocks.append(x[:,:,:width].reshape(k*n,width))
            offset.extend(np.tile(np.log(p),k))
            targets.extend(np.arange(k)*n+g+len(offset)-k*n)
            sizes.extend([n]*k);cols.append(k);clean.extend(h);uniform.extend(nu)
            labels.extend(.75*(np.arange(k)==v)+.25*nu);weights.extend([w]*k)
        self.x=np.vstack(blocks);self.offset=np.array(offset);self.targets=np.array(targets)
        self.rows=np.repeat(np.arange(len(sizes)),sizes);self.starts=np.r_[0,np.cumsum(sizes)[:-1]]
        self.cases=np.repeat(np.arange(len(cols)),cols)
        self.h,self.nu,self.obs=map(np.array,(clean,uniform,labels))
        self.obs*=np.array(weights)

    def objective(self,w):
        logit=self.offset+self.x@w
        un=np.exp(logit-np.maximum.reduceat(logit,self.starts)[self.rows])
        prob=un/np.add.reduceat(un,self.starts)[self.rows]
        g=prob[self.targets]
        prior=np.bincount(self.cases,weights=self.h*g)[self.cases]
        joint=.75*self.h*g+.25*self.nu*prior
        mass=.75*self.h+.25*self.nu
        nz=self.obs>0
        score=-(self.obs[nz]*np.log(joint[nz]/mass[nz])).sum()
        weight=np.divide(self.obs,joint,out=np.zeros_like(joint),where=joint>0)
        common=np.bincount(self.cases,weights=.25*self.nu*weight)[self.cases]
        grad=self.h*g*(.75*weight+common)
        dy=prob*grad[self.rows]
        dy[self.targets]-=grad
        return score+2*w@w,self.x.T@dy+4*w

    def fit(self):
        start=np.zeros(self.x.shape[1])
        opt=minimize(self.objective,start,jac=True,method="L-BFGS-B",options={"ftol":1e-11,"maxiter":200})
        if not opt.success:
            raise ArithmeticError(opt.message)
        return opt.x,dict(start=float(self.objective(start)[0]),loss=float(opt.fun),steps=int(opt.nit))
