"""Use a conflicting paid report to challenge its incumbent using two other live slots."""
from collections import Counter, defaultdict
from fractions import Fraction as F

import joblib
import numpy as np

from experiments.io import sha, atomic_json
from . import benchmark_frames_bound_state_sources as exp
from . import certify_frames_concrete_response as bounds

obs, ex, base, run, trial = exp.obs, exp.ex, exp.base, exp.run, exp.trial
ROOT = exp.ROOT/'conflicting-value'
FAMILY = exp.FAMILY+128


def companion_menu(plan, q, owners, legal, ledger, cutoff):
    return {f for f in owners if sum(1 for s,c in plan.items() if s!=q[1] and c.frame and c.value
        and (f,s) in legal and exp.same_snapshot(f,c.frame,s,ledger,cutoff)) >= 2}


def main(args):
    read=trial.read
    public=read(exp.ROOT/'public.json'); frozen=read(exp.ROOT/'policy.json')
    parent=read(exp.ROOT/'scores.json')
    assert parent['policy']==sha(exp.ROOT/'policy.json') and frozen['public']==sha(exp.ROOT/'public.json')
    assert all(t['preds']==s['native'] for s,t in zip(public,frozen['rows'],strict=True)), 'Include existing hits.'
    lock=dict(code=sha(__file__),parent=sha(exp.ROOT/'scores.json'),family=FAMILY,
        protocol='Keep the same cross-fit rate of confirming a publicly expected return and take its '
        'exact complement. Precommit only competitors that have two other nonempty source-bound fields in '
        'that arms own simulated state, and require that they still cohere in its actual decoded state. '
        'The incumbent must own the read or share its recorded writer; competitor must not. Require all '
        'original prior guards and posterior MAP plus .25 margin, strictly positive likelihood evidence, '
        'no competing prior update. Before opening any actual responses freeze proposals for every frame. '
        'Original sources, same registered read, exact .25 uniform channel. Candidate-alone ceiling '
        'keeps baselines fixed, knows labels and ignores the likelihood and downstream vetoes.')
    def save(p,obj):
        if (ROOT/p).is_file():assert read(ROOT/p)==obj
        else:atomic_json(ROOT/p,obj)
    save('protocol.json',lock)
    rows=read(exp.previous.ROOT/'rows.json');picks=read(exp.previous.ROOT/'choices.json')['rows']
    inp=defaultdict(list)
    for s,t in zip(public,frozen['rows'],strict=True):inp[tuple(s['key'])].append((s,t))
    records,parents,shared,_,menus,xs=ex.load(args)
    fit=joblib.load(ex.ROOT/'heads.joblib');fit=(*fit[:2],joblib.load(obs.ROOT/'weights.joblib'),fit[3])
    pre=joblib.load(run.ROOT/'request-heads.joblib')
    contexts={}; proposed=[];diag=Counter()
    for rec,p,pick,m,x in zip(records,parents,picks,menus,xs,strict=True):
        masked=base.run.study.design.public_record(rec)
        pub,_,_=masked[0].original[0]; key=pub.key
        if key not in inp:continue
        q=tuple(pick['q'][pick['chosen']]); v=tuple(inp[key][0][0]['value'])
        scoped=[(s,t) for s,t in inp[key] if s['start'] in s['connected']]
        diag['references']+=len(inp[key]);diag['read_incumbent']+=len(scoped)
        if not scoped:continue
        h=(p['rotation']+1)%3
        table=base.p.routing.search.FrameMenu(masked,shared[1],shared[0])
        _,probes,_,_=base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
        decoder=base.p.job.verifier.direct_decoder(masked,q,shared[1])
        alt=None
        if q in m:
            acts,_=ex.options(masked,{q:m[q]},x,q,h,shared,fit,pre);alt=acts[q][1]
        def make_decode(decode,old,test):
            def current(report):
                native=decode(report,old)
                arms={a:native[k] for a,k in exp.CONTROLS.items()}
                veto={i for i,b in old.items() if b.delta[b.field.column(report)]>.25}
                if test:
                    t,b=test
                    if t.i not in veto and b.delta[b.field.column(report)]>.25:
                        new=decode(report,{**old,t.i:b})
                        joint=ex.prior.shared_gate.revise(native,new,t.i,t.incumbent,t.target)
                        arms={'candidate':joint['candidate'],**obs.audit.separate(native,new,t)}
                        veto.add(t.i)
                return arms,veto
            return current
        decode=make_decode(decoder,probes,alt);before,_=decode(v)
        legal=set(pub.menu); ledger=table.ledger;cut=pub.key[1]-1
        candidates=[f for f in pub.frames if f not in scoped[0][0]['connected']]
        possible={a:sorted(companion_menu(plan,q,candidates,legal,ledger,cut)) for a,(plan,refs) in before.items()}
        queue=[]
        for s,t in scoped:
            assert list(q)==s['q']
            w=1-np.array(t['clean']);noise=1-s['uniform']/s['n']
            z={a:exp.admitted(s,s['start'],ts,w,noise) for a,ts in possible.items()}
            diag['candidate_has_alternative']+=bool(possible['candidate'])
            diag['posterior_candidate']+=z['candidate']!=s['start']
            unmasked=exp.admitted(s,s['start'],candidates,w,noise)
            diag['posterior_without_companions']+=unmasked!=s['start']
            pr=np.asarray(s['priors'][-1]);post=pr*(.75*w+.25*noise);post/=post.sum()
            j=int(post.argmax());c=s['ids'].index(s['start'])
            queue.append(dict(i=s['i'],start=s['start'],eligible=possible,choice=z,posterior_choice=s['ids'][j],
                posterior_gap=float(post[j]-post[c]),pre_gap=float(pr[j]-pr[c])))
        proposed.append(dict(key=list(key),q=list(q),value=list(v),refs=queue))
        if any(z!=ref['start'] for ref in queue for z in ref['choice'].values()):
            contexts[key]=(decode,ledger,legal,candidates)
    save('choices.json',proposed)
    bykey={tuple(r['key']):r for r in proposed}
    scored=[]; opportunities=[];oracle=F()
    for rec,row in zip(records,rows,strict=True):
        key=tuple(row['key']);n=row['n'];entry=bykey.get(key)
        counts={a:np.asarray(row['counts']['candidate' if a=='previous_candidate' else a]).copy() for a in exp.ARMS}
        if entry:
            q=tuple(entry['q']);v=tuple(entry['value'])
            actual,(_,ys)=base.p.old.single_cell(rec,q);alphabet=shared[1][5].get(q[1],{()})
            assert len(alphabet)==n
            mass=(3*int(actual!=v)+F(n-int(v in alphabet),n))/4
            for ref in entry['refs']:
                i=ref['i'];y=ys[i]
                if y and ref['start']!=y and y in ref['eligible']['candidate']:
                    # No source change is permitted unless the current binding is the registered start.
                    # Give that prerequisite for free on all returns, for a conservative oracle ceiling.
                    oracle+=mass;opportunities.append(dict(key=list(key),i=i,mass=str(mass),factual_conflict=actual!=v))
            if key in contexts:
                decode,ledger,legal,candidates=contexts[key]
                for response in (alphabet|{actual})-{v}:
                    native,veto=decode(response)
                    for a,(plan,pointers) in native.items():
                        live=companion_menu(plan,q,candidates,legal,ledger,key[1]-1)
                        for ref in entry['refs']:
                            i=ref['i'];old=ref['start'];new=ref['choice'][a];y=ys[i]
                            if new==old or pointers[i]!=old or i in veto or new not in live:continue
                            diff=int(bool(y) and new==y)-int(bool(y) and old==y)
                            counts[a][:,1]+=diff*np.asarray([response==actual,response in alphabet])
                            diag[a+'/factual_new']+=response==actual
                            diag[a+'/uniform_new']+=response in alphabet
        scored.append(dict(key=row['key'],labels=row['labels'],n=n,counts=counts))
    metrics={}
    for name, ix in [('five',2),('full',0)]:
        def values(row,a):
            f,u=row['counts'][a]
            return [(3*int(f[j])+F(int(u[j]),row['n']))/4 for j in (ix,1)]
        table=run.prev.past.paired.paired(scored,exp.ARMS,values,FAMILY)
        metrics[name]=table['state'];metrics['source']=table['copy_source']
    save('scores.json',dict(choices=sha(ROOT/'choices.json'),protocol=sha(ROOT/'protocol.json'),
        previous=sha(exp.previous.ROOT/'rows.json'),counts=dict(diag),metrics=metrics,
        candidate_only_extra_upper_pp=100*float(oracle)/sum(r['labels'] for r in rows),oracle_cases=opportunities))
    print(dict(diag),len(opportunities),float(oracle),flush=True)


if __name__=='__main__':
    main(base.prep.prev.prev.parser().parse_args())
