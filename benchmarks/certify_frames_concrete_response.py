"""Test whether changing the source law alone can beat a shared-pointer control on this roster."""
from collections import defaultdict, Counter
from fractions import Fraction

import joblib

from experiments.io import sha
from . import audit_frames_concrete_response as audit
from . import certify_frames_shared_read as limits
from .adjudicate_frames_multi_source import outer_endpoint

ex=audit.experiment;run,base,trial=ex.run,ex.base,ex.trial
FAMILY=audit.FAMILY+128


def possible(p,raw,paired,g,c,nu):
    # Multiply the desired strict gap inequality by its positive denominator.
    # At a positive margin, target clean probability 1 and every other clean
    # probability 0 jointly maximize target MAP and the margin over the incumbent.
    z=sum(p);t=p[g];inc=p[c]
    return (all(pr[g]-pr[c]<=.25 for pr in (raw,paired,p)) and
            9*t+4*nu*(t-inc)>nu*z and (3+nu)*t>=nu*max(p))


def point(counts, n):
    f,u=counts
    return (3*f[1]+Fraction(u[1],n))/4


def main(args):
    read=trial.read; records,parents,shared,previous,menus,xs=ex.load(args)
    root=ex.ROOT; scores=read(root/'scores.json'); rows=read(root/'rows.json'); audit_report=read(root/'audit.json')
    assert scores['rows']==sha(root/'rows.json') and audit_report['parent']==sha(root/'scores.json')
    pre=joblib.load(run.ROOT/'request-heads.joblib'); pts=defaultdict(list);units=[];details=[];coverage=Counter()
    for rec,p,row,m,x in zip(records,parents,rows,menus,xs,strict=True):
        pub=rec[0].original[0][0];key=pub.key
        h=(p['rotation']+1)%3
        pi=trial.pair_priors(rec,h,shared) if m else {}
        v,w=pre[h];new=[run.model.tilt(pi[i],v.transform(z)@w) for i,z in enumerate(x)]
        by_addr=[]
        for o in row['options']:
            q=tuple(o['q']);den=row['labels'];n=o['n']
            na=o['counts']['no_new_update'];nb=o['counts']['native_trippy']
            native=point(na,n)-point(nb,n);ans=dict.fromkeys(['nominee_only','unranked_correct','common'],Fraction())
            if q in m:
                value,(_,truth)=base.p.old.single_cell(rec,q);alpha=shared[1][5].get(q[1],{()});assert len(alpha)==n
                cand=defaultdict(list)
                for t in m[q]:
                    y=truth[t.i]
                    if not y or y==t.incumbent:continue
                    info=shared[0][key,t.i];ids=info['ids'];g,c=ids.index(t.target),ids.index(t.incumbent)
                    probs=[Fraction.from_float(float(a)) for a in new[t.i]]
                    if not possible(probs,info['p'],pi[t.i],g,c,0):continue
                    noise_ok=possible(probs,info['p'],pi[t.i],g,c,Fraction(1,n))
                    categories=['common']
                    if t.target==y:
                        categories.append('unranked_correct')
                        if o['details']['target']==t.target and o['details']['i']==t.i:categories.append('nominee_only')
                    for name in categories:cand[name].append((t,noise_ok))
                for name,tests in cand.items():
                    def allowed(z):
                        return any((either or z not in alpha) and t.witness.column(z)==(1 if t.target==q[0] else 2)
                                   for t,either in tests)
                    clean=int(allowed(value)); uniform=sum(map(allowed,alpha))
                    # One new nomination can help at most one reference. Shared
                    # assignment can only erase an existing control lead there.
                    clean=min(clean,den-na[0][1])
                    uniform=min(uniform,n*den-na[1][1])
                    if name=='common':
                        clean=min(clean,nb[0][1]);uniform=min(uniform,nb[1][1])
                    ans[name]=(3*clean+Fraction(uniform,n))/4
            curr={name:native+g for name,g in ans.items()}
            # Any subset of the reference coordinates may instead receive a common
            # assignment. Even knowing all labels cannot create a new lead where
            # the original predictions agreed. This aggregate bound ignores all
            # nomination and likelihood restrictions.
            curr['arbitrary_shared']=(3*min(na[0][1],den-nb[0][1])+Fraction(min(na[1][1],n*den-nb[1][1]),n))/4
            curr['common']=min(curr['common'],curr['arbitrary_shared'])
            assert point(o['counts']['candidate'],n)-point(o['counts']['trippy_mpnet'],n)<=curr['common']
            assert point(o['counts']['candidate'],n)-point(nb,n)<=curr['nominee_only']<=curr['unranked_correct']
            by_addr.append(curr)
        for mode,inds in [('primary',[row['chosen']]),('best_registered_address',range(len(by_addr)))]:
            for name in by_addr[0]:
                pts[mode+'/'+name].append(max(by_addr[j][name] for j in inds))
        details.append(dict(key=row['key'],options=[{n:str(v) for n,v in c.items()} for c in by_addr]))
        units.append(dict(key=[(key[0],)],endpoints=den))
    denoms=Counter()
    for u in units:denoms[u['key'][0][0]]+=u['endpoints']
    d=list(denoms);ns=list(denoms.values());out={};alpha=Fraction(1,40*FAMILY)
    for name,ds in pts.items():
        by=defaultdict(Fraction)
        for u,v in zip(units,ds,strict=True):by[u['key'][0][0]]+=v
        cluster=[by[k] for k in d]
        if all(v>=0 for v in cluster):
            n=len(d);bad=sum(a==0 for a in ns)**n
            tail=Fraction(sum(v==0 for v in cluster)**n-bad,n**n-bad)
            cert=dict(lower=float(tail),upper=float(tail),excludes_positive_lower=tail>alpha,
                      permits_oracle_positive_lower=tail<alpha)
        else:cert=limits.certify(units,ds,FAMILY)
        out[name]=dict(delta_pp=float(100*sum(ds)/sum(ns)),outer=[outer_endpoint(cluster,ns,z,alpha) for z in (1,-1)],**cert)
    ex.receipt('source-ceilings.json',dict(code=sha(__file__),scores=sha(root/'scores.json'),audit=sha(root/'audit.json'),
        family=FAMILY,results=out,rows=details,
        scope='Fixed native outputs at the two registered addresses. Give any possible source-dependent clean '
        'literal likelihood an oracle choice but retain the .25 gap, prior and uniform noise. Candidate-only '
        'bounds keep native TripPy fixed. A common assignment can only erase an existing TripPy lead; the '
        'arbitrary_shared bound ignores all evidence, nominations and costs apart from the registered address.'))
    print({n:(v['delta_pp'],v['lower'],v['upper']) for n,v in out.items()},flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
