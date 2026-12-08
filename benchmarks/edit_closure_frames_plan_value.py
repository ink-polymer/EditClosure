"""Predict the source score of the actual closed decoder using public hypothetical reports."""
from collections import defaultdict
from dataclasses import replace
import json

import numpy as np
from scipy.special import softmax

from . import benchmark_frames_reply_posterior as posterior

engine = posterior.engine
model, prev = engine.model, engine.prev


def public_record(rec):
    frame, address, sensors, local = rec
    pub = frame.original[0][0]
    # No raw historical values, factual response, target, or cached gold
    # objects can be accessed by the hypothetical decoder.
    item = ((pub,None,None), *frame.original[1:3])
    return replace(frame,original=item), address, sensors, local


def public_support(field, alphabet, spec):
    values = set(alphabet) | {v for v in field.values if v is not None}
    # Include witnesses for each logically possible coarse response bin.
    if spec:
        for cue in spec.cue:
            values.add((cue,))
        for entity in spec.offer:
            for sign in (False,True):
                token=json.dumps([sign,json.loads(entity)],ensure_ascii=False,separators=(',',':'))
                values.add((token,))
                for cue in spec.cue:
                    values.add(tuple(sorted({token,cue})))
    # Reserve one named simulation outcome for the imputer's open class.
    other=('<unseen>',)
    other=(json.dumps([False,other[0]],separators=(',',':')),)
    while other in values:
        other=(json.dumps([False,other[0]],separators=(',',':')),)
    return sorted(values|{other})


class Forecaster:
    def __init__(self, rec, assets, priors):
        self.rec=public_record(rec)
        frame,_,_,local=self.rec
        self.frame=frame
        self.pub=frame.original[0][0]
        self.pool=model.questions(frame,local)
        self.priors=priors
        self.h,fitted,self.native,self.saved,self.vocab=assets
        fresh,_=prev.snapshot.mem.new_frame(frame,frame.original[1],local,fitted,self.h)
        (self.current,_,_),_,self.prep,*_=fresh.original
        self.ids=self.prep[1][2]
        self.start=self.prep[2][True][1]
        assert not prev.base.ENGINE.switch.pure_switch(self.current)
        self.common={}

    def address(self,q):
        if q in self.common:return self.common[q]
        pub=self.pub;frame=self.frame;h=self.h
        alpha=self.vocab.get(q[1],{()})
        field,old,_=prev.old.menu.proposals(frame,q,self.rec[3],*self.saved[:2],alpha)
        spec=self.pool.get(q)
        values=public_support(field,alpha,spec)
        cols=np.array([field.column(v) for v in values])
        width=np.bincount(cols,minlength=len(field.values))
        assert min(width)>0
        nu=np.array([1/len(alpha) if v in alpha else 0. for v in values])
        sensors=prev.base.exp.field.channels(self.native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
        prepared=(*self.prep[:3],self.prep[-1] if q==frame.original[1] else [])
        pending=[a for a in prepared[-1] if a.address==q]
        compiled=prev.base.ENGINE.compile_one(self.current,h[0],h[1],h[3],h[4],h[5],.30,
                    trip=False,prepared=prepared,address=q) if pending else None
        sensor_moves=[{} for _ in sensors]
        for s,by_hit in zip(sensors,sensor_moves,strict=True):
            i=s.test.link; c=self.ids.index(self.start[i]); prior=frame.ordering[1][i]
            for hit in (True,False):
                post=prev.base.exp.field.posterior(prior,self.ids.index(q[0]),s.factor(hit))
                j,margin=prev.base.exp.field.move(prior,post,c)
                if margin>.25:by_hit[hit]=(i,self.ids[j],margin)
        # A concrete report can affect the incumbent only through nominations,
        # field-test hits, and report bins. Use the frozen eligible item order.
        signatures={}
        groups=defaultdict(list)
        for t,v in enumerate(values):
            ck=compiled[1](v) if compiled else None
            hits=tuple(s.test.hit(v) for s in sensors)
            key=(ck,hits,cols[t],spec.column(v) if spec else 0)
            groups[key].append(t)
        for (ck,hits,col,z),indices in groups.items():
            v=values[indices[0]]
            items=compiled[2](v)[3] if compiled else []
            changed={}
            for s,hit,by_hit in zip(sensors,hits,sensor_moves,strict=True):
                if hit in by_hit:
                    i,f,margin=by_hit[hit]
                    changed[i]=self.item(i,f,q,v,margin)
            items=[e for e in items if e[0].link not in changed]+list(changed.values())
            for i,b in enumerate(old):
                if b.delta[col]>.25:
                    items=[e for e in items if e[0].link!=i]+[self.item(i,b.predicted[col],q,v,b.delta[col])]
            signatures[indices[0]]=(indices,z,items)
        law=[]
        for x in prev.identity.source_design(frame,q,self.rec[3],field):
            clean=prev.identity.pair.predict(x,field.background,self.saved[1])
            law.append(clean[:,cols]/width[cols])
        data=dict(spec=spec,values=values,nu=nu,groups=signatures,law=law,alphabet=alpha)
        self.common[q]=data
        return data

    def item(self,i,f,q,v,margin):
        return (prev.base.ENGINE.Alternative(i,int(f),self.start[i],q,v,1.,{}),float(margin))

    def predict(self,q,head,*,audit=False):
        d=self.address(q);spec=d['spec'];vs=d['values'];nu=d['nu']
        new,proposal=model.probe(self.rec,spec,self.priors,head,d['alphabet'])
        bins=np.array([spec.column(v) for v in vs]) if spec else np.zeros(len(vs),int)
        refs=np.empty((len(self.start),len(vs)),int)
        for rep,(ix,z,base_items) in d['groups'].items():
            eligible=base_items
            for i,b in new.items():
                if b.delta[z]>.25:
                    eligible=[e for e in eligible if e[0].link!=i]+[self.item(i,b.predicted[z],q,vs[rep],b.delta[z])]
            selected=prev.base.ENGINE.admit(self.current,self.start,eligible,.25)
            selected,_=prev.snapshot.shared.paired_exchange.exchange(self.current,self.ids,*self.frame.ordering,
                                                                       self.start,selected,eligible)
            refs[:,ix]=np.array(selected)[:,None]
        effects=[];plus=0.;minus=0.;old_value=0.
        for i,f in enumerate(self.start):
            prior=np.asarray(self.priors[self.pub.key,i]['p'] if (self.pub.key,i) in self.priors else self.frame.ordering[1][i])
            law=d['law'][i]
            if i in new:
                x,_=model.design(self.rec,spec,i)
                m=softmax(x@head[0]);noise=np.bincount(bins,weights=nu,minlength=len(m))
                mass=.75*m+.25*noise
                clean=(new[i].posterior.T*mass-.25*prior[:,None]*noise)/(.75*prior[:,None])
                clean=np.maximum(clean,0.)
                clean/=clean.sum(axis=1,keepdims=True)
                # Lift the learned coarse law into concrete values. A bin's
                # within-bin proportions come from the frozen concrete model.
                splits=np.column_stack([law[:,bins==b].sum(axis=1) for b in range(len(m))])
                assert np.all(splits>0)
                law=law*clean[:,bins]/splits[:,bins]
            law=.75*law+.25*nu
            np.testing.assert_allclose(law.sum(axis=1),1.,atol=3e-10)
            hit=(np.array(self.ids)[:,None]==refs[i])&(np.array(self.ids)[:,None]!=0)
            gain=(law*hit).sum(axis=1)-(np.array(self.ids)==f)*(f!=0)
            effects.append(gain.tolist())
            plus+=float(prior@np.maximum(gain,0.))
            minus+=float(prior@np.maximum(-gain,0.))
            if f:old_value+=prior[self.ids.index(f)]
        row=dict(q=q,value=plus-minus,correct=plus,harm=minus,start=old_value,proposal=proposal,
                 priority=spec.priority if spec else 0.,cue=bool(spec and spec.cue),offer=bool(spec and spec.offer),
                 changed_branches=int((refs!=np.array(self.start)[:,None]).any(axis=0).sum()),effects=effects)
        if audit:return row,vs,refs
        return row
