"""Test a verified simultaneous swap for exactly two publicly identified offers."""

from collections import Counter, defaultdict
from pathlib import Path
import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_frames_referring as run
from benchmarks.results.edit_closure_frames_lineage_20261206.verify import exact_check
from experiments.io import atomic_json, sha


FAMILY=run.FAMILY+32


def exchange(pub, ids, rows, prior, original, current, eligible):
    indices=[i for i,l in enumerate(pub.links) if l.action=='request_compare']
    if len(indices)!=2:
        return current,'other_action'
    first,second=indices
    s,t=original[first],original[second]
    if not s or not t or s==t or any(original[i]!=current[i] for i in indices):
        return current,'different_start'
    for a,delta in sorted(eligible,key=lambda pair:-pair[1]):
        if delta<=.25 or a.link not in indices or a.incumbent!=current[a.link]:
            continue
        i=a.link
        j=second if i==first else first
        if a.frame!=current[j]:
            continue
        old_f,other=current[i],current[j]
        # Require the entire two-member set and its proposed order to be
        # licensed by a single visible list. A read of one member alone
        # cannot identify either position in an otherwise unordered set.
        if not any(rows[i][ids.index(other)][flag] and rows[j][ids.index(old_f)][flag]
                   for flag in ('set_pos','offered_pos')):
            return current,'no_complete_public_pair'
        if 'discourse_probs' not in a.features:
            continue
        alt,inc,_=a.features['discourse_probs']
        swap=alt*prior[j][ids.index(old_f)]
        stay=inc*prior[j][ids.index(other)]
        if (swap-stay)/max(swap+stay,1e-12)<=.25:
            return current,'weak_order_evidence'
        out=list(current)
        out[i],out[j]=current[j],current[i]
        return tuple(out),'exchanged'
    return current,'no_verified_occupied_source'


def rescored(rec,new,heads,policy,rank,previous,exhaustive=False):
    _,rows,_=rec
    (pub,past,turn),q,prep,*_=new
    ids=prep[1][2]
    prior=[policy[0].probabilities(x) for x in rows]
    compiled,embedding=run.plans.compile_inputs(new,heads)
    clean=run.base.prev.native.read_log(past,q)
    alpha=set(heads[0][-1].get(q[1],((),)))
    known={pub.bank[f].get(q[1],()) for f in pub.frames}
    groups=run.base.engine.decode.letter_groups(alpha,clean,lambda v:v if exhaustive or v in known else compiled[1](v))
    gold,truth=run.base.prev.native.target(turn,pub)
    amounts=defaultdict(lambda:np.zeros((2,2),dtype=np.int64))
    factual={}
    for group in groups:
        report=min(group)
        raw=compiled[2](report)
        for rules in (True,False):
            menu=run.plans.rank.menu(pub,q,report,raw,compiled[4],heads[2],embedding,rules=rules)
            p=rank.predict_proba(menu.features)[:,1]
            best,marginal,_=run.plans.rank.decide(menu,p)
            old=prep[2][rules][1]
            changed,why=exchange(pub,ids,rows,prior,old,best[1],raw[3])
            arm='candidate' if rules else 'rules_off_closed'
            outputs={arm:(best[0],changed),'original_'+arm:best}
            if rules:
                # In a two-permutation hypothesis space both coordinate-wise
                # MAP decisions choose the same orientation as the joint MAP.
                outputs['matched_marginal']=(marginal[0],changed)
                if clean in group:
                    factual={'decision':why,'initial':list(old),'before':list(best[1]),
                             'after':list(changed),'labels':list(truth),
                             'confirmed':[(a.link,a.frame,round(d,4)) for a,d in raw[3] if d>.25]}
            for k,out in outputs.items():
                amounts[k]+=run.base.engine.decode.conditional_points(out,q,group,alpha,clean,gold,truth)
    for arm in ('candidate','rules_off_closed'):
        if previous is not None:
            assert previous['outcomes'][arm]==amounts['original_'+arm].tolist()
        assert np.array_equal(amounts[arm][:,0],amounts['original_'+arm][:,0])
    return {k:v.tolist() for k,v in amounts.items() if not k.startswith('original_')},factual


def main():
    args=run.plans.source.setup.arguments()
    folder=args.output
    lock=run.base.prev.read_json(folder/'freeze.json')
    blob=folder/'referring-heads.joblib'
    assert sha(blob)==lock['head']
    policy,matched=joblib.load(blob)
    heads,split,stream,rank=run.inputs(args)
    h=(matched['all'],*heads[1:])
    atomic_json(folder/'exchange-lock.json',{'runner':sha(__file__),'source_policy':sha(blob),'family':FAMILY,
                'source_floor':.25,'matched_set_size':2,'additional_reads':0})
    diagnostics={}
    for fold in ('rank_fit','gate_fit','select'):
        rows=[]
        records=[]
        if fold!='rank_fit':
            old=run.plans.source.pairs(folder,fold+'-all-rows.json.gz')
        for i,rec in enumerate(stream(fold)):
            new,audit=run.route(*rec,policy,'all')
            prev=None if fold=='rank_fit' else old[i]
            if audit.get('activated'):
                change,case=rescored(rec,new,h,policy,rank,prev)
                if fold!='rank_fit':
                    cold,other=rescored(rec,new,h,policy,rank,prev,exhaustive=True)
                    assert cold==change and case==other
                records.append({'key':new[0][0].key,'address':new[1],**case})
                if prev is not None:
                    prev={**prev,'outcomes':{**prev['outcomes'],**change}}
            if prev is not None:
                rows.append(prev)
        diagnostics[fold]=records
        if fold!='rank_fit':
            score=run.base.prev.prior.scorer.score(rows,{'roster':{'test':split['roster'][fold]},
                                                    'family':FAMILY,'bootstrap_draws':500000})
            score.pop('factorial_prediction_change_frames')
            exact_check(rows,score)
            v=np.array([[run.base.scores(a,'candidate'),run.base.scores(b,'candidate')]
                        for a,b in zip(rows,old,strict=True)])
            clusters=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
            score['vs_single_binding']=run.base.prev.prior.scorer.stats.comparisons(clusters,v,
                                        {'metrics':['state','copy_source'],'controls':['single_binding']},FAMILY)
            score['stage']='training_partition_'+fold
            run.base.prev.prior.dev.write_records(folder/(fold+'-exchange-rows.json.gz'),rows)
            atomic_json(folder/(fold+'-exchange-scores.json'),score)
        print(fold,Counter(r['decision'] for r in records),flush=True)
    atomic_json(folder/'exchange-cases.json',diagnostics)


if __name__=='__main__':
    main()
