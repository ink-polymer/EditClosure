"""One field observation can update a named reference and its public discourse partner."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from . import prepare_frames_association_fit as parent
from . import edit_closure_frames_joint_references as paired

run, model = parent.run,parent.channel


def public_edge(pub,left,right):
    a,b=pub.links[left],pub.links[right]
    if a.action==b.action:return True
    xa={(slot,v) for slot,values in a.cues.items() for v in values}
    return any((slot,v) in xa for slot,values in b.cues.items() for v in values)


def links(menu,w):
    edges={}
    for pair in menu.pairs:
        left,right=pair.positions
        if public_edge(menu.pub,left,right):
            prior=paired.probabilities(pair,w,True)
            edges[left]=right,prior
            edges[right]=left,prior.T
    return edges


@dataclass
class Update:
    design:object
    direct:object
    peer:object
    peer_index:int|None
    peer_start:int|None
    joint:np.ndarray
    forecast:dict

    def prob(self, bit, q, value, plan):
        t=self.design.test
        a=model.base.plan_bit(plan,q,value,t.predicate)
        s=t.ids.index(plan[1][t.i])
        j=t.ids.index(plan[1][self.peer_index]) if self.peer is not None else 0
        return self.joint[bit,a,s,j]


def propagate(d,prior,original,clean,noisy,edge=None,peer_info=None):
    direct,_,forecast=model.posterior(d,prior,original,clean,noisy)
    if edge is None:
        return Update(d,direct,None,None,None,noisy[:,:,:,None],forecast)
    j,pair=edge
    np.testing.assert_allclose(pair.sum(axis=1),prior,rtol=1e-9,atol=2e-12)
    ids=d.test.ids
    assert ids==peer_info['ids']
    # The previous single-source conditional is shared. No second likelihood or
    # second corruption is applied when propagating it along the pair dependency.
    cp=np.divide(pair,prior[:,None],out=np.zeros_like(pair),where=prior[:,None]>0)
    cj=clean.sum(axis=1)@cp
    joint=noisy[:,:,:,None]*cp[None,None,:,:]
    obs=joint.sum(axis=(1,2))
    mass=obs.sum(axis=1)
    peer_prior=pair.sum(axis=0);inc=ids.index(peer_info['start']);p0=np.asarray(peer_info['p'])
    post=np.divide(obs,mass[:,None],out=np.tile(peer_prior,(len(mass),1)),where=mass[:,None]>0)
    best=post.argmax(axis=1);k=np.arange(len(best))
    gap=post[k,best]-post[:,inc]
    # A licensed peer change must be backed by a positive clean likelihood
    # contrast through an owner or an explicitly shared write in this cell.
    connected=np.array([x['source_owner'] or x['shared_origin'] for x in d.test.features],bool)
    factual=clean.sum(axis=1)
    centered=factual-factual.sum(axis=1)[:,None]*prior
    attributable=centered[:,connected]@cp[connected]
    def relative(values):
        return np.divide(values,peer_prior,out=np.zeros_like(values),where=peer_prior>0)
    signal=relative(cj)
    support=relative(attributable)
    allowed=(mass>0)&(best!=0)&(best!=inc)&(gap>.25)&(peer_prior[best]-peer_prior[inc]<=.25)&(p0[best]-p0[inc]<=.25)
    allowed &= (signal[k,best]>signal[:,inc]+1e-12)&(support[k,best]>support[:,inc]+1e-12)
    delta=np.where(allowed,gap,0.)
    peer=run.prev.identity.binary.Probe(d.field,ids,post,np.where(allowed,np.asarray(ids)[best],ids[inc]),delta)
    factual_gain=float((cj[k,best]-cj[:,inc])[allowed].sum())
    noise_gain=float((d.noise*(peer_prior[best]-peer_prior[inc]))[allowed].sum())
    assert abs(mass@delta-(.75*factual_gain+.25*noise_gain))<2e-10
    forecast=dict(forecast)
    forecast['links']+=1
    forecast['clean_gain']+=factual_gain;forecast['noise_gain']+=noise_gain
    forecast['clean_licenses']+=float(cj[allowed].sum())
    forecast['noise_licenses']+=float(d.noise[allowed].sum())
    forecast['peak']=max(forecast['peak'],float(delta.max()))
    return Update(d,direct,peer,j,peer_info['start'],joint,forecast)


def subsets(active):
    for size in range(1,len(active)+1):
        yield from combinations(active,size)


def feasible(plan,start,subset,probes,bit):
    expected=list(start[1])
    for i in subset:
        expected[i]=int(probes[i].predicted[bit])
    return tuple(plan[1])==tuple(expected)
