"""Propose historical fields whose two recorded offer profiles make different predictions."""
from dataclasses import dataclass

import numpy as np

from . import benchmark_frames_bound_state_sources as previous


@dataclass(frozen=True)
class Test:
    i: int
    target: int
    incumbent: int
    q: tuple
    target_value: tuple
    incumbent_value: tuple
    features: dict

    def column(self, value):
        return 0 if value == self.target_value else 1 if value == self.incumbent_value else 2


def address_tests(pub, local, info, address):
    ledger = previous.origins.Ledger(pub, local)
    cutoff = pub.key[1] - 1
    cells = {}
    for f, slot in pub.menu:
        event = ledger.at(f,slot,cutoff)
        v = event.value if event else pub.bank.get(f,{}).get(slot,())
        if v:
            cells[f,slot] = v, bool(event)
    result = []
    coverage = set()
    for i, ref in enumerate(pub.links):
        if ref.action != 'switch_frame':
            continue
        meta = info[pub.key,i]
        inc = meta['start']
        if not inc:
            continue
        for f in pub.frames:
            if f == inc:
                continue
            choices = []
            for q in pub.menu:
                owner,slot = q
                if owner!=f or q==address or q not in cells or (inc,slot) not in cells:
                    continue
                tv,tw = cells[q]
                cv,cw = cells[inc,slot]
                if tv==cv:
                    continue
                coverage.add(q)
                unique=sum(cells.get((o,slot),(None,False))[0]==tv for o in pub.frames)==1
                cue=bool(set(tv).intersection(ref.cues.get(slot,())))
                mentioned=bool(set(tv).intersection(pub.mentions.get(slot,())))
                props=dict(slot=slot, target_written=tw, incumbent_written=cw, unique=unique,
                           cue=cue, mention=mentioned, five=slot in previous.run.TRAVEL,
                           holder_similarity=float(pub.similarity.get(f,0.)),
                           incumbent_similarity=float(pub.similarity.get(inc,0.)),
                           target_age=1/max(1,pub.key[1]-pub.created[f]),
                           incumbent_age=1/max(1,pub.key[1]-pub.created[inc]))
                score=(cue,mentioned,tw and cw,unique,tw,props['five'])
                choices.append((score,q,Test(i,f,inc,q,tv,cv,props)))
            if choices:
                # Stable tie break, independent of training or assessment labels.
                priority=max(z[0] for z in choices)
                result.append(min((z for z in choices if z[0]==priority),key=lambda z:z[1])[2])
    return result, len(coverage)


def source_features(t, owner):
    role='target' if owner==t.target else 'incumbent' if owner==t.incumbent else 'other'
    p=t.features
    return {**p,'role':role,'role/slot':role+'/'+p['slot'],
            **{role+'/'+k:v for k,v in p.items() if k!='slot'}}


def proposal(t, ids, priors, kernel, alphabet):
    p=np.asarray(priors[-1])
    raw_noise=[int(t.target_value in alphabet)/len(alphabet),int(t.incumbent_value in alphabet)/len(alphabet)]
    noise=np.array([*raw_noise,1-sum(raw_noise)])
    table=p[:,None]*(.75*kernel+.25*noise)
    a,c=ids.index(t.target),ids.index(t.incumbent)
    mass=table[:,0].sum()
    gap=(table[a,0]-table[c,0])/mass
    confirmed=(table[:,0].argmax()==a and gap>.25 and kernel[a,0]>kernel[c,0] and
               all(pr[a]-pr[c]<=.25 for pr in priors))
    return dict(q=list(t.q),i=t.i,target=t.target,inc=t.incumbent,tv=list(t.target_value),cv=list(t.incumbent_value),
        prior=float(p[a]),inc_prior=float(p[c]),gap=float(gap),confirmed=bool(confirmed),mass=float(mass),
        clean_gain=float((p[a]*kernel[a,0]-p[c]*kernel[c,0])*confirmed),
        noise_gain=float((p[a]-p[c])*noise[0]*confirmed),**t.features)


def best(options):
    def order(a):
        gain=.75*a['clean_gain']+.25*a['noise_gain']
        return (gain, a['gap'], a['prior'], a['cue'], a['unique'])
    return min(options,key=lambda a:(tuple(-x for x in order(a)),a['q'],a['i']))
