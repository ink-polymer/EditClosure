"""Refine a single descriptor observation into its returned field value."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import benchmark_frames_fork_witness as witness


@dataclass
class Responses:
    query: object
    index: dict
    bit: np.ndarray
    noise: np.ndarray
    background: np.ndarray
    evidence: np.ndarray
    ids: list

    def column(self, value):
        return self.index.get(value, len(self.bit)-2+self.query.column(value))


def design(rec, query, alphabet):
    frame, _, _, (events, parents) = rec
    pub = frame.original[0][0]
    owner, slot = query.address
    ids = list(frame.original[2][1][2])
    writes = events.get(slot, ())
    live = [pub.bank.get(f, {}).get(slot, ()) for f in ids]
    values = {(), *live, *(e.value for e in writes), *( (a,) for a in query.terms)}
    for bank in (pub.current, pub.recent, pub.mentions, *(l.cues for l in pub.links)):
        values.add(bank.get(slot, ()))
    values = sorted(values)
    m = len(values) + 2
    index = {v:i for i,v in enumerate(values)}
    bit = np.array([*(query.column(v) for v in values), 0, 1], dtype=int)
    noise = np.zeros(m)
    for v in alphabet:
        noise[index.get(v,m-2+query.column(v))] += 1/len(alphabet)
    resident = np.zeros((len(ids),m))
    recent = np.zeros_like(resident)
    ever = np.zeros_like(resident)
    before_fork = np.zeros_like(resident)
    updated_after = np.zeros_like(resident)
    since = np.zeros(m)
    any_write = np.zeros(m)
    for e in writes:
        assert e.turn < pub.key[1]
        j=index[e.value]
        any_write[j]+=1
        since[j]=max(since[j],1/(pub.key[1]-e.turn))
    for j,f in enumerate(ids):
        if not f:
            continue
        if slot in pub.bank.get(f,{}):
            resident[j,index[live[j]]]=1.
        birth=pub.created[f]
        for e in writes:
            c=index[e.value]
            if e.destination==f:
                ever[j,c]=1.
                recent[j].fill(0.)
                recent[j,c]=1.
                if e.turn>birth:
                    updated_after[j,c]=1.
            if e.destination and e.destination==parents.get(f) and e.turn<birth:
                before_fork[j].fill(0.)
                before_fork[j,c]=1.
    frequency=resident[1:].sum(axis=0)
    parent=ids.index(parents[owner]) if parents.get(owner) in ids else 0
    idx=ids.index(owner)
    known=(np.arange(m)<m-2).astype(float)
    nonempty=known.copy();nonempty[index[()]]=0.
    def public_hit(bank):
        x=np.zeros(m)
        if slot in bank:
            x[index[bank[slot]]]=1
        return x
    public=np.column_stack((known,nonempty,1-known,resident[idx],recent[idx],ever[idx],
        before_fork[idx],updated_after[idx],resident[parent],frequency/max(1,len(ids)-1),
        since,np.log1p(any_write),public_hit(pub.current),public_hit(pub.recent),public_hit(pub.mentions),
        noise, (frequency==1)*known))
    base=np.column_stack((public,public*bit[:,None]))
    evidence=[]
    for j,f in enumerate(ids):
        features=np.column_stack((resident[j],recent[j],ever[j],before_fork[j],updated_after[j],
            resident[j]/np.maximum(1,frequency),resident[j]-resident[idx],ever[j]-ever[idx],
            resident[j]*before_fork[idx],recent[j]*updated_after[idx],resident[j]*resident[idx]))
        family=np.array([f==owner, f!=0 and f==parents.get(owner), f!=0 and parents.get(f)==owner,
                         bool(f and parents.get(f) and parents.get(f)==parents.get(owner)), not f])
        evidence.append(np.column_stack((features,features*bit[:,None],
                        (public[:,None,:]*family[None,:,None]).reshape(m,-1))))
    return Responses(query,index,bit,noise,base,np.array(evidence),ids)


def fit_logit(rows):
    """Each likelihood is normalized over outcomes of the already known bit."""
    matrices, labels, weights=zip(*rows,strict=True)
    widths=np.array([len(x) for x in matrices])
    starts=np.r_[0,np.cumsum(widths)[:-1]]
    idx=np.repeat(np.arange(len(widths)),widths)
    x=np.vstack(matrices)
    truth=starts+np.asarray(labels)
    weights=np.asarray(weights)
    def loss(w):
        s=x @ w
        largest=np.maximum.reduceat(s,starts)
        exp=np.exp(s-largest[idx])
        sums=np.add.reduceat(exp,starts)
        g=exp/sums[idx]
        g[truth]-=1.
        return weights @ (largest+np.log(sums)-s[truth])+2.*(w@w), x.T@(weights[idx]*g)+4.*w
    opt=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                 options={'ftol':1e-11,'maxiter':400})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def balance(rows, cols, logits):
    """Entropy projection of a positive association table onto fixed marginals."""
    association=np.exp(np.clip(logits-logits.mean(axis=0),-12.,12.))
    joint=association*(rows[:,None]*cols)
    positive=rows>0
    for _ in range(1000):
        joint*=cols/joint.sum(axis=0)
        joint[positive]*=(rows[positive]/joint.sum(axis=1)[positive])[:,None]
        if np.max(np.abs(joint.sum(axis=0)-cols))<2e-12:
            return joint
    raise ArithmeticError('Failed to preserve the reported-value distribution')


def probabilities(field,p,clean_bit,x,w):
    """Return the full and source-blind joint tables, sharing both observable marginals."""
    full=np.zeros((len(p),len(field.bit)))
    blind=np.zeros_like(full)
    for b in (0,1):
        cols=field.bit==b
        prior=p*(clean_bit if b else 1-clean_bit)
        mass=prior.sum()
        if mass<=0:
            continue
        conditional=softmax(field.background[cols]@w[0])
        joint=balance(prior/mass,conditional,x[:,cols]@w[1])
        full[:,cols]=mass*joint
        blind[:,cols]=prior[:,None]*conditional
    for table in (full,blind):
        table*=.75
        table+=.25*p[:,None]*field.noise
        np.testing.assert_allclose(table.sum(axis=1),p,atol=2e-11)
    np.testing.assert_allclose(full.sum(axis=0),blind.sum(axis=0),atol=2e-11)
    return full,blind


def source_features(field,frame,i):
    link=frame.original[0][0].links[i]
    inc=frame.original[2][2][True][1][i]
    mask=np.array([f==inc for f in field.ids])[:,None,None]
    x=field.evidence
    return np.concatenate((x,x[:,:,:11]*mask,x[:,:,:11]*(link.action=='request_compare')),axis=2)


def options(rec,query,ref,binary,weights,alphabet):
    """One returned value is reused for every active reference at this address."""
    if query is None:
        return {}, {}, (0.,0.), []
    frame,_,_,local=rec
    pub=frame.original[0][0]
    field=design(rec,query,alphabet)
    nu=field.noise[field.bit==1].sum()
    opts=[{},{}]; utilities=[0.,0.]; diagnostics=[]
    for i,l in enumerate(pub.links):
        if l.action not in witness.ranking.TARGET:
            continue
        r=ref[pub.key,i];p=np.asarray(r['p']);c=field.ids.index(r['start'])
        xs,ctx=witness.model.designs(frame,local,query,i)
        coarse,s=witness.model.conditional(p,xs,ctx,binary,nu)
        noisy_bit=np.divide(s*coarse[1],p,out=np.full_like(p,s),where=p>0)
        clean=np.clip((noisy_bit-.25*nu)/.75,0,1)
        full,blind=probabilities(field,p,clean,source_features(field,frame,i),weights)
        for mode,table in enumerate((full,blind)):
            mass=table.sum(axis=0)
            posterior=table.T/mass[:,None]
            for b in (0,1):
                cols=field.bit==b
                pooled=table[:,cols].sum(axis=1)/mass[cols].sum()
                np.testing.assert_allclose(pooled,coarse[b],atol=2e-10)
            acts=[witness.prev.base.exp.field.move(p,a,c) for a in posterior]
            pred=[field.ids[j] for j,_ in acts]
            delta=np.array([v for _,v in acts])
            opts[mode][i]=witness.prev.identity.binary.Probe(field,field.ids,posterior,pred,delta)
            for col,(j,g) in enumerate(acts):
                if g>.25:
                    utilities[mode]+=mass[col]*(posterior[col,j]-(posterior[col,c] if field.ids[c] else 0.))
        diagnostics.append((i,c,p,coarse,full,blind,field))
    return *opts, tuple(utilities), diagnostics
