"""Learn dependence between co-occurring historical references, with one shared observation."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from . import benchmark_frames_clean_marginal as report


@dataclass
class Pair:
    positions: tuple
    ids: list
    offset: np.ndarray
    unary: np.ndarray
    relation: np.ndarray


def pairs(pub,local,infos):
    # A disjoint matching in public annotation order, preferring adjacent references
    # of the same act. The source IDs and labels play no role in the matching.
    remaining=list(range(len(pub.links)))
    result=[]
    while len(remaining)>=2:
        left=remaining.pop(0)
        link=pub.links[left]
        right=next((j for j in remaining if pub.links[j].action==link.action),remaining[0])
        remaining.remove(right)
        peer=pub.links[right]
        a,b=infos[pub.key,left],infos[pub.key,right]
        ids=a['ids']
        assert ids==b['ids']
        n=len(ids)
        idx=np.asarray(ids)
        parent=np.array([local[1].get(g) or -1 for g in ids])
        birth=np.array([pub.created.get(g,-1) for g in ids])
        def clues(l):
            return {(s,v) for s,values in l.cues.items() for v in values}
        def unary(l, prior):
            cues=clues(l)
            out=[]
            for pos,g in enumerate(ids):
                resident=pub.bank.get(g,{})
                matching=sum(v in resident.get(s,()) for s,v in cues)
                conflicting=sum(bool(resident.get(s)) and v not in resident[s] for s,v in cues)
                out.append([g==0,g==prior['start'],matching,conflicting,g==pub.frames[-1],
                            pub.similarity.get(g,0.),1./max(1,pub.key[1]-birth[pos]) if g else 0.])
            return np.asarray(out)
        u=unary(link,a)[:,None,:]+unary(peer,b)[None,:,:]
        present=(idx[:,None]>0)&(idx[None,:]>0)
        same=(idx[:,None]==idx[None,:])&present
        family=(parent[:,None]==parent[None,:])&(parent[:,None]>0)&present&~same
        earlier=(birth[:,None]<birth[None,:])&present
        parent_of=(idx[:,None]==parent[None,:])&present
        rel=np.stack([same,(idx[:,None]==0)&(idx[None,:]==0),earlier,
                      (idx[:,None]<idx[None,:])&present,parent_of,parent_of.T,
                      family,(birth[:,None]==birth[None,:])&present&~same],axis=2)
        ca,cb=clues(link),clues(peer)
        selectors=[True,link.action==peer.action,link.action=='request_compare' and peer.action=='request_compare',
                   bool(ca&cb),bool(ca and cb and not ca&cb)]
        features=np.concatenate([rel*s for s in selectors],axis=2).astype(float)
        origin=np.log(np.asarray(a['p']))[:,None]+np.log(np.asarray(b['p']))[None,:]
        result.append(Pair((left,right),ids,origin,u.reshape(n*n,-1),features.reshape(n*n,-1)))
    return result


def fit(examples,coupled):
    samples=[]
    for pair,gold in examples:
        x=np.column_stack((pair.unary,pair.relation)) if coupled else pair.unary
        a,b=[pair.ids.index(gold[j]) for j in pair.positions]
        samples.append((x,pair.offset.ravel(),a*len(pair.ids)+b))
    return report.model.fit_marginal(samples)


def probabilities(pair,w,coupled):
    x=np.column_stack((pair.unary,pair.relation)) if coupled else pair.unary
    return softmax(pair.offset.ravel()+x@w).reshape(pair.offset.shape)


def single_observation(prior, conditionals):
    """Clean marginal joints for each reference. A single latent choice emits the report."""
    left,right=conditionals
    count=(left is not None)+(right is not None)
    if not count:
        raise ValueError('The observation needs at least one source-conditional law.')
    # No outer product of likelihoods for the same field.
    a,b=prior.sum(axis=1),prior.sum(axis=0)
    jl=0. if left is None else a[:,None]*left
    jr=0. if right is None else b[:,None]*right
    return ((jl+(0. if right is None else prior@right))/count,
            (jr+(0. if left is None else prior.T@left))/count)


def propose(opt,pair_list,weights,source,design,marginal_weight,coupled):
    field,x,offset=design
    marginal=softmax(offset+x@marginal_weight)
    # Start with the frozen singleton law. Only paired positions are overridden.
    probes,original,_=report.model.propose(opt,source,design,marginal_weight,'calibrated')
    if not pair_list or not probes:
        return probes,original
    joints={}
    before={}
    for pair in pair_list:
        if not any(j in opt['tests'] for j in pair.positions):
            continue
        prior=probabilities(pair,weights,coupled)
        margins=(prior.sum(axis=1),prior.sum(axis=0))
        conditionals=[]
        for j,p in zip(pair.positions,margins,strict=True):
            t=opt['tests'].get(j)
            if t is None:
                conditionals.append(None)
            else:
                clean=report.run.route.donor.channel.predict(t['x'],t['h'],source)
                conditionals.append(report.model.project(clean,p,marginal)/p[:,None])
        for j,p,joint in zip(pair.positions,margins,single_observation(prior,conditionals),strict=True):
            if j in opt['tests']:
                before[j],joints[j]=p,joint
    stats=dict(slot=opt['q'][1],links=len(probes),peak=0.,clean_gain=0.,noise_gain=0.,
               clean_licenses=0.,noise_licenses=0.)
    for j,t in opt['tests'].items():
        inc=t['start']; p=before.get(j,t['p'])
        if j in joints:
            clean_joint=joints[j]
        else:
            kernel=report.run.route.donor.channel.predict(t['x'],t['h'],source)
            clean_joint=report.model.project(kernel,p,marginal)
        noisy=.75*clean_joint+.25*p[:,None]*field.noise
        mass=noisy.sum(axis=0)
        post=noisy.T/mass[:,None]
        winner=post.argmax(axis=1); y=np.arange(len(winner))
        gap=post[y,winner]-post[:,inc]
        accept=(t['allowed'][winner,y] & (gap>.25) & (p[winner]-p[inc]<=.25)
                & (t['p'][winner]-t['p'][inc]<=.25))
        delta=np.where(accept,gap,0.)
        ids=np.asarray(t['ids'])
        fresh=report.run.prev.identity.binary.Probe(field,t['ids'],post,np.where(accept,ids[winner],ids[inc]),delta)
        if j not in joints:
            np.testing.assert_array_equal(probes[j].predicted,fresh.predicted)
        probes[j]=fresh
        stats['peak']=max(stats['peak'],float(delta.max()))
        stats['clean_gain']+=float((clean_joint[winner,y]-clean_joint[inc])[accept].sum())
        stats['noise_gain']+=float((field.noise*(p[winner]-p[inc]))[accept].sum())
        stats['clean_licenses']+=float(clean_joint.sum(axis=0)[accept].sum())
        stats['noise_licenses']+=float(field.noise[accept].sum())
        np.testing.assert_allclose(post.T@mass,p,atol=2e-12)
        np.testing.assert_allclose(clean_joint.sum(axis=0),marginal,atol=2e-12)
    return probes,stats
