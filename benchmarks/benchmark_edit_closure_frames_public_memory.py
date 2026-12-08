"""Share a learned public-history imputation across all one-read methods."""

from collections import Counter
import joblib
import numpy as np
from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_field_test as experiment
from . import edit_closure_frames_public_memory as memory


run,shared,route=experiment.run,experiment.shared,experiment.route
PARENT=experiment.PARENT.parent/'edit_closure_frames_scored_source_20261206'
FAMILY=1360


def environment(args):
    heads,split,stream,rank=run.inputs(args)
    corpus,_,_,_=run.base.prev.inputs(args)
    lock=run.base.prev.read_json(PARENT/'freeze.json')
    blob=PARENT/'field-and-control.joblib'
    assert sha(blob)==lock['heads'] and sha(experiment.__file__)==lock['runner']
    assert sha(experiment.field.__file__)==lock['model']
    channel,selector,matched=joblib.load(blob)
    heads=matched,*heads[1:]
    policy,_=joblib.load(shared.PARENT/'referring-heads.joblib')
    focus=joblib.load(shared.PARENT/'focus-prior-heads.joblib')['focus']
    old_model,_=joblib.load(experiment.PARENT/'route-and-matched.joblib')
    forms,_=joblib.load(run.plans.UPSTREAM/'value-form-heads.joblib')
    index=experiment.field.lexicon(heads[0][-1])
    def items(fold):
        for rec,ds in shared.stream_records(stream(fold)):
            pub=rec[0][0][0]
            turns=corpus[pub.key[0]]['turns']
            frame=experiment.build(rec,ds,focus,policy,heads,turns,old_model,index)
            q,sensors,_,_=experiment.pick(frame,channel,selector,heads[0][-1])
            local=memory.history(turns,pub.key[1],heads[0][0].alias,forms)
            yield frame,q,sensors,local
    return heads,split,rank,items


def new_frame(frame,q,local,head,heads):
    item=experiment.at(frame,q)
    (pub,past,turn),_,prep,*extra=item
    new=memory.reconstruct(pub,head,*local)
    if pub.bank==new.bank:
        return experiment.Frame(item,frame.ordering,{}),False
    old=prep[1]
    pool=run.base.engine.models.prior_options(new,heads[0][-1])
    prior=run.base.engine.decode.table(new,pool,prep[0],None,heads[1],heads[0][3],heads[0][2])
    # Only the state-side public ledger is varied. The source model, route,
    # typed report predicates, pre-read source rows and nominations are frozen.
    prior=prior[0],prior[1],*old[2:]
    locks={r:run.base.engine.binding.restore(new,prior,rules=r) for r in (True,False)}
    assert all(locks[r][1]==prep[2][r][1] for r in locks)
    updated=(new,past,turn),q,(prep[0],prior,locks,prep[-1]),*extra
    return experiment.Frame(updated,frame.ordering,{}),True


def coverage(frame,q,sensors,heads,clean):
    item=experiment.at(frame,q)
    (pub,_,turn),_,prep,*_=item
    compiled,embedding=run.plans.compile_inputs(item,heads)
    raw,_=experiment.amend(pub,q,clean,compiled[2](clean),prep,frame.ordering[1],sensors,heads)
    menu=run.plans.rank.menu(pub,q,clean,raw,prep[1],heads[2],embedding)
    gold=run.base.prev.native.target(turn,pub)[0]
    def complete(plan):
        state={}
        for s,c in zip(menu.fields,plan,strict=True):
            value=clean if (c.frame,s)==q else c.value
            if value:
                state[s]=value
        return state==gold
    available=[complete(p) for p in menu.plans]
    return any(available)


def main():
    args=run.plans.source.setup.arguments()
    heads,split,rank,items=environment(args)
    blocks=[[] for _ in range(3)]
    for frame,q,_,local in items('rank_fit'):
        pub,past,_=frame.original[0]
        vals,rows=memory.candidate(pub,q,*local)
        real=run.base.prev.native.read_log(past,q)
        blocks[run.partition(pub.key[0])].append((rows,vals.index(real) if real in vals else len(vals)-1))
    fit=run.pointing.discourse.fit_ranker
    held=[fit([r for j,b in enumerate(blocks) if j!=g for r in b]) for g in range(3)]
    head=fit([r for b in blocks for r in b])
    audit=Counter()
    for g,rows in enumerate(blocks):
        for x,y in rows:
            p=held[g].probabilities(x)
            j=int(p.argmax())
            if p[j]-p[0]<=.02 or j==len(x)-1:
                j=0
            audit.update({'frames':1,'correct_old':y==0,'covered':y<len(x)-1,'correct_new':j==y,
                          'changed':j!=0,'improvements':j!=0 and j==y,'harms':j!=0 and y==0})
    matched_training=[]
    for frame,q,_,local in items('rank_fit'):
        new,_=new_frame(frame,q,local,head,heads)
        matched_training.append(new.original)
    assert [list(i[0][0].key) for i in matched_training]==split['roster']['rank_fit']
    matched=run.plans.source.previous.refit_trippy(matched_training,heads)
    del matched_training
    h=matched,*heads[1:]
    blob=args.output/'imputer-and-control.joblib'
    with atomic_binary(blob,replace=False) as f:
        joblib.dump((head,matched),f,compress=3)
    atomic_json(args.output/'freeze.json',{'heads':sha(blob),'model':sha(memory.__file__),'runner':sha(__file__),
            'parent':sha(PARENT/'freeze.json'),'out_of_fold_public_value_accuracy':dict(audit),'family':FAMILY,
            'reads_per_scored_frame':1,'read_floor':.30,'source_floor':.25,'state_floor':.02,
            'train_log_field_labels':sum(map(len,blocks)),'fit_dialogues':len(split['dialogues']['rank_fit'])})
    print('Frozen one-field historical reconstruction',dict(audit),flush=True)
    for fold in ('gate_fit','select'):
        previous=run.plans.source.pairs(PARENT,fold+'-rows.json.gz')
        output=[]
        counts=Counter()
        for i,(frame,q,sensors,local) in enumerate(items(fold)):
            pub,past,turn=frame.original[0]
            assert previous[i]['key']==list(pub.key) and previous[i]['address']==list(q)
            new,changed=new_frame(frame,q,local,head,heads)
            clean=run.base.prev.native.read_log(past,q)
            row,_=experiment.evaluate(new,q,sensors,h,rank,clean)
            if i%89==0:
                brute,_=experiment.evaluate(new,q,sensors,h,rank,clean,True)
                assert row['outcomes']==brute['outcomes']
                counts['exhaustive_checks']+=1
            def categorize(prefix,hit,available):
                if hit and not available:
                    raise ValueError('A successful plan is missing from its own menu')
                counts[prefix+('correct' if hit else 'covered_not_chosen' if available else 'missing_plan')]+=1
            old_coverage=coverage(frame,q,sensors,heads,clean)
            new_coverage=coverage(new,q,sensors,h,clean)
            categorize('before_',previous[i]['outcomes']['candidate'][0][0],old_coverage)
            categorize('after_',row['outcomes']['candidate'][0][0],new_coverage)
            counts['gained_coverage']+=int(new_coverage and not old_coverage)
            counts['lost_coverage']+=int(old_coverage and not new_coverage)
            counts['state_corrected']+=max(0,row['outcomes']['candidate'][0][0]-previous[i]['outcomes']['candidate'][0][0])
            counts['state_harmed']+=max(0,previous[i]['outcomes']['candidate'][0][0]-row['outcomes']['candidate'][0][0])
            counts['changed_ledger_frames']+=changed
            counts['public_value_correct_before']+=clean==pub.bank[q[0]].get(q[1],())
            counts['public_value_correct_after']+=clean==new.original[0][0].bank[q[0]].get(q[1],())
            row['coverage']={'old':bool(old_coverage),'new':bool(new_coverage)}
            output.append(row)
        score=run.base.prev.prior.scorer.score(output,{'roster':{'test':split['roster'][fold]},
                                                     'family':FAMILY,'bootstrap_draws':500000})
        score.pop('factorial_prediction_change_frames')
        shared.exact_check(output,score)
        score['stage']='training_partition_'+fold
        score['coverage_factual_response']=dict(counts)
        clusters=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in output]
        values=np.array([[run.base.scores(r,'candidate'),run.base.scores(p,'candidate'),run.base.scores(r,'matched_marginal')]
                         for r,p in zip(output,previous,strict=True)])
        score['other_controls']=run.base.prev.prior.scorer.stats.comparisons(clusters,values,
                                   {'metrics':['state','copy_source'],'controls':['previous','matched_marginal']},FAMILY)
        run.base.prev.prior.dev.write_records(args.output/(fold+'-rows.json.gz'),output)
        atomic_json(args.output/(fold+'-scores.json'),score)
        print(fold,score['scores_percent']['candidate'],dict(counts),flush=True)


if __name__=='__main__':
    main()
