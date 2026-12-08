"""Support-aware metrics. The independent sampling unit is a program."""
from collections import Counter
from .checks import require


def add_ratio(out,name,num,den):
    out[name+'_numerator']=int(num);out[name+'_denominator']=int(den)
    out[name]=float(num/den) if den else None


class TrajectoryMetrics:
    def __init__(self,truth,pred):
        require(len(truth)==len(pred) and bool(truth), 'Initial prediction length mismatch')
        self.counts=Counter();self.initial_correct=[a==b for a,b in zip(truth,pred)]
        self.initial_accuracy=sum(self.initial_correct)/len(truth)
        self.initial_exact=all(self.initial_correct)
        self.trajectory_exact=self.initial_exact
        self.first_failure=None if self.initial_exact else 0
        self.prev_truth=list(truth);self.prev_pred=list(pred);self.steps=0

    def step(self,truth,pred,reachable):
        require(len(truth)==len(pred)==len(self.prev_truth), 'Prediction length mismatch')
        self.steps+=1;c=self.counts;last=Counter()
        exact=all(a==b for a,b in zip(truth,pred))
        self.trajectory_exact &= exact
        if not exact and self.first_failure is None:self.first_failure=self.steps
        c['state_exact']+=exact;c['steps']+=1
        for i,(before,after,prev,p) in enumerate(zip(self.prev_truth,truth,self.prev_pred,pred)):
            correct=p==after;changed=before!=after
            bucket='changed' if changed else 'unchanged'
            c[bucket+'_num']+=correct;c[bucket+'_den']+=1
            last[bucket+'_num']+=correct;last[bucket+'_den']+=1
            c['accuracy_num']+=correct;c['accuracy_den']+=1
            last['accuracy_num']+=correct;last['accuracy_den']+=1
            if not changed and prev==before:
                c['retention_num']+=correct;c['retention_den']+=1;last['retention_num']+=correct;last['retention_den']+=1
            if i not in reachable:
                c['outside_reach_num']+=correct;c['outside_reach_den']+=1;last['outside_reach_num']+=correct;last['outside_reach_den']+=1
            elif not changed:
                c['masked_reach_num']+=correct;c['masked_reach_den']+=1;last['masked_reach_num']+=correct;last['masked_reach_den']+=1
        c['last_exact']=exact
        self.last_counts=last
        self.prev_truth=list(truth);self.prev_pred=list(pred)

    def snapshot(self):
        out={'initial_accuracy':self.initial_accuracy,'initial_exact':self.initial_exact,
             'whole_trajectory_exact':self.trajectory_exact,'whole_state_exact':bool(self.counts['last_exact']),
             'first_failure':self.first_failure,'first_failure_censored':self.first_failure is None,
             'steps':self.steps,'whole_state_exact_fraction':self.counts['state_exact']/max(1,self.steps)}
        for metric in ('accuracy','changed','unchanged','retention','outside_reach','masked_reach'):
            add_ratio(out,metric,self.last_counts[metric+'_num'],self.last_counts[metric+'_den'])
            add_ratio(out,metric+'_cumulative',self.counts[metric+'_num'],self.counts[metric+'_den'])
        return out


def law_result(left,right,truth):
    # Agreement alone may reward a never-update model.
    return {'agreement':left==right,'left_correct':left==truth,'right_correct':right==truth,
            'agreement_and_both_correct':left==right==truth}


def one_step_scores(before,truth,pred):
    require(len(before)==len(truth)==len(pred) and bool(truth), 'One-step prediction length mismatch')
    out={'accuracy':sum(a==b for a,b in zip(truth,pred))/len(truth),'whole_state_exact':truth==pred}
    for name,want in (('changed',True),('unchanged',False)):
        indices=[i for i,(a,b) in enumerate(zip(before,truth)) if (a!=b)==want]
        out[name]=sum(truth[i]==pred[i] for i in indices)/len(indices) if indices else None
    return out
