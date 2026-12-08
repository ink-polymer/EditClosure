"""Fit SGD overwrite calibration to the composed terminal-state likelihood."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_coupled as coupled
from . import benchmark_edit_closure_sgd_repair as repair
from . import edit_closure_noisy_dialogue as noisy
from . import edit_closure_recalibrated_dialogue as local
from .edit_closure_dialogue import delayed_snapshots, fit_reader, plans, read_split


IDENTITY = np.asarray(local.IDENTITY)
METHODS = ('frozen_address', 'refit_robust', 'terminal', 'ec2', 'mi', 'oracle')
NOISE = (0., repair.RATE)


def trajectory_batches(trajectories):
    weights, targets = defaultdict(list), defaultdict(list)
    for dialogue, edits in trajectories:
        for i, domain in enumerate(dialogue.domains):
            shape = len(edits), len(domain)
            weights[shape].append([np.r_[keep, writes] for keep, writes in (turn[i] for turn in edits)])
            targets[shape].append([turn.reference[i] for turn in dialogue.turns])
    batches = []
    for (steps, width), sequences in sorted(weights.items()):
        w = np.swapaxes(sequences, 0, 1)
        log_odds, log_writes = local.action_logits(w.reshape((-1, width+1)))
        log_writes = log_writes.reshape(w.shape[:2]+(width,))
        derivative = np.stack((log_writes, np.broadcast_to(np.arange(width)==0, log_writes.shape),
                               np.broadcast_to(np.arange(width)==1, log_writes.shape)), axis=-1)
        batches.append((log_odds.reshape(w.shape[:2]), derivative, np.asarray(targets[steps,width]).T))
    return batches


def kernels(parameters, log_odds, features):
    keep = expit(parameters[0]*log_odds+parameters[1])
    d_keep = np.zeros((*keep.shape,5))
    d_keep[:,:,0] = keep*(1.-keep)*log_odds
    d_keep[:,:,1] = keep*(1.-keep)
    values = softmax(features@parameters[2:],axis=-1)
    centered = features-np.sum(values[...,None]*features,axis=2,keepdims=True)
    writes = (1.-keep[...,None])*values
    d_writes = -values[...,None]*d_keep[:,:,None,:]
    d_writes[:,:,:,2:] += writes[...,None]*centered
    return keep,d_keep,writes,d_writes


def loss_and_gradient(parameters, batches, penalty):
    loss, gradient, count = 0., np.zeros(5), 0
    for log_odds, features, labels in batches:
        keep,d_keep,writes,d_writes = kernels(parameters,log_odds,features)
        p = np.zeros_like(writes[0])
        p[:,0] = 1.
        dp = np.zeros_like(d_writes[0])
        i = np.arange(len(p))
        for k,dk,w,dw,y in zip(keep,d_keep,writes,d_writes,labels,strict=True):
            p,dp = propagate(p,dp,k,dk,w,dw)
            truth = p[i,y]
            # The loss is floored only for numerical underflow and its derivative is zero there.
            active = truth>1e-300
            loss -= np.log(np.maximum(truth,1e-300)).sum()
            gradient -= np.sum(dp[i[active],y[active]]/truth[active,None],axis=0)
            count += len(y)
    deviation = parameters-IDENTITY
    return loss/count+penalty*float(deviation@deviation), gradient/count+2.*penalty*deviation


def propagate(p, dp, keep, d_keep, writes, d_writes):
    return keep[:,None]*p+writes, keep[:,None,None]*dp+p[:,:,None]*d_keep[:,None,:]+d_writes


def fit_terminal(trajectories):
    batches = trajectory_batches(trajectories)
    penalty = .002
    result = minimize(loss_and_gradient, IDENTITY, args=(batches,penalty), jac=True, method='L-BFGS-B',
                      bounds=((.15,3.),(-4.,4.),(.15,3.),(-4.,4.),(-4.,4.)))
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'Terminal calibration failed: {result.message}')
    return result.x, {'labels':sum(y.size for _,_,y in batches), 'penalty':penalty,
                      'original_nll':loss_and_gradient(IDENTITY,batches,0.)[0],
                      'terminal_nll':loss_and_gradient(result.x,batches,0.)[0]}


def query_batches(trajectories):
    metadata = defaultdict(list)
    for dialogue, edits in trajectories:
        counts = np.cumsum([[name in turn.earlier_call for name in dialogue.slots]
                            for turn in dialogue.turns],axis=0)>0
        for i,(name,domain) in enumerate(zip(dialogue.slots,dialogue.domains,strict=True)):
            reports = np.asarray([domain.index(turn.earlier_call[name]) if name in turn.earlier_call else -1
                                  for turn in dialogue.turns])
            if np.any((reports>=0)&(reports<2)):
                raise ValueError('Training query outside the reportable alphabet')
            metadata[len(edits),len(domain)].append(np.column_stack((reports,counts.sum(axis=1))))
    return [(*batch,*np.asarray(rows).transpose(2,1,0))
            for batch,(_,rows) in zip(trajectory_batches(trajectories),sorted(metadata.items()),strict=True)]


def normalize_visible(p, dp, floor):
    reportable, d_reportable = p[:,2:],dp[:,2:]
    mass = reportable.sum(axis=1,keepdims=True)
    normalized = np.divide(reportable,mass,out=np.full_like(reportable,1./reportable.shape[1]),where=mass>0.)
    centered = d_reportable-normalized[:,:,None]*d_reportable.sum(axis=1,keepdims=True)
    d_normalized = np.divide(centered,mass[:,:,None],out=np.zeros_like(centered),where=mass[:,:,None]>0.)
    return ((1.-floor)*normalized+floor/reportable.shape[1],(1.-floor)*d_normalized)


def scored_loss(p, dp, weights):
    active = (p>1e-300)&(weights>0.)
    return (-np.sum(weights*np.log(np.maximum(p,1e-300))),
            -np.sum(dp[active]*(weights[active]/p[active])[:,None],axis=0))


def query_loss(parameters, batches, floor, penalty):
    """Average terminal log loss after one uniformly chosen legal read and its noise."""
    loss, gradient, count = 0.,np.zeros(5),0
    rate = repair.RATE
    for odds,features,labels,reports,counts in batches:
        keep,d_keep,writes,d_writes = kernels(parameters,odds,features)
        p,dp = np.zeros_like(writes[0]),np.zeros_like(d_writes[0])
        p[:,0] = 1.
        a,da = normalize_visible(p,dp,floor)
        pending = np.full(len(p),-1)
        retention,d_retention = np.ones(len(p)),np.zeros((len(p),5))
        overwrite,d_overwrite = np.zeros_like(p),np.zeros_like(dp)
        alphabet = np.arange(2,p.shape[1])
        for k,dk,w,dw,target,new,total in zip(keep,d_keep,writes,d_writes,labels,reports,counts,strict=True):
            fresh = new>=0
            a[fresh],da[fresh] = normalize_visible(p[fresh],dp[fresh],floor)
            pending[fresh] = new[fresh]
            retention[fresh],d_retention[fresh] = 1.,0.
            overwrite[fresh],d_overwrite[fresh] = 0.,0.
            p,dp = propagate(p,dp,k,dk,w,dw)
            overwrite,d_overwrite = propagate(overwrite,d_overwrite,k,dk,w,dw)
            d_retention = k[:,None]*d_retention+retention[:,None]*dk
            retention *= k

            absent = np.flatnonzero((total>=2)&(pending<0))
            active = np.flatnonzero((total>=2)&(pending>=0))
            value,derivative = scored_loss(p[absent,target[absent]],dp[absent,target[absent]],np.ones(len(absent)))
            loss += value
            gradient += derivative
            count += len(absent)+len(active)
            y = target[active]
            column = np.maximum(y-2,0)
            prior = a[active,column]*(y>=2)
            d_prior = da[active,column]*(y>=2)[:,None]
            b = overwrite[active,y]
            db = d_overwrite[active,y]
            r,dr = retention[active],d_retention[active]
            fraction = 1./total[active]
            value,derivative = scored_loss(b+r*prior,db+r[:,None]*d_prior+prior[:,None]*dr,1.-fraction)
            loss += value
            gradient += derivative

            likelihood = rate/len(alphabet)+(1.-rate)*(y[:,None]==alphabet)
            mass = (1.-rate)*a[active]+rate/len(alphabet)
            d_mass = (1.-rate)*da[active]
            post = likelihood*prior[:,None]/mass
            d_post = (likelihood[:,:,None]*d_prior[:,None,:]-post[:,:,None]*d_mass)/mass[:,:,None]
            probability = b[:,None]+r[:,None]*post
            dp_read = db[:,None,:]+dr[:,None,:]*post[:,:,None]+r[:,None,None]*d_post
            noise = rate/len(alphabet)+(1.-rate)*(pending[active,None]==alphabet)
            value,derivative = scored_loss(probability,dp_read,noise*fraction[:,None])
            loss += value
            gradient += derivative
    if count==0:
        raise ValueError('No eligible one-read training frames')
    deviation = parameters-IDENTITY
    return loss/count+penalty*float(deviation@deviation),gradient/count+2.*penalty*deviation


def fit_query(trajectories, floor):
    batches = query_batches(trajectories)
    penalty = .01
    result = minimize(query_loss,IDENTITY,args=(batches,floor,penalty),jac=True,method='L-BFGS-B',
                      bounds=((.15,3.),(-4.,4.),(.15,3.),(-4.,4.),(-4.,4.)))
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'One-read calibration failed: {result.message}')
    return result.x, {'penalty':penalty,'original_nll':query_loss(IDENTITY,batches,floor,0.)[0],
                      'one_read_nll':query_loss(result.x,batches,floor,0.)[0]}


def prefixes(trajectories, parameters=None):
    for d, edits in trajectories:
        calls = [t.earlier_call for t in d.turns]
        adjusted = edits if parameters is None else local.recalibrate(edits,parameters)
        for t, anchors, posterior in delayed_snapshots(d.slots,d.domains,calls,adjusted):
            if len(anchors)<2:
                continue
            entries = tuple(sorted(anchors.items()))
            fields = tuple(d.domains[i].index(calls[anchor[0]][d.slots[i]]) for i,anchor in entries)
            if any(v<2 for v in fields):
                raise ValueError('Unexpected read value outside the official noise alphabet')
            yield noisy.Prefix(d.cluster,d.service,t,tuple(posterior),entries,d.turns[t].reference,fields)


def returns(prefix, rate):
    _, _, _, decoders = noisy.design(prefix,rate)
    _, outcomes, _ = noisy.future_outcomes(prefix,decoders)
    return [noisy.actual_expected(r,y,rate,'iid') for r,y in zip(outcomes,prefix.fields,strict=True)]


def panel(training, development, floor, fixed, setting, parameters):
    train = list(repair.build(prefixes(training,parameters),floor))
    raw = list(prefixes(development,parameters))
    dev = list(repair.build(raw,floor))
    robust = coupled.out_of_fold(train,dev,setting)
    result = []
    for item,row in zip(raw,dev,strict=True):
        history, old = fixed[row.key]
        if row.history!=history:
            raise ValueError('Calibration changed the eligible historical fields')
        p = noisy.condition(item,floor)
        picks = {'frozen_address':old, 'refit_robust':robust[row.key],
                 'terminal':row.policies['analytic'], 'ec2':row.policies['ec2'], 'mi':row.policies['mi']}
        scores = {}
        for rate in NOISE:
            all_values = returns(p,rate)
            if rate==repair.RATE:
                np.testing.assert_allclose(row.exact,all_values,rtol=0.,atol=1e-12)
            scores[str(rate)] = {**{m:all_values[i] for m,i in picks.items()},'oracle':max(all_values)}
        nll = -np.mean([np.log(max(v[i],1e-300)) for v,i in zip(p.posterior,p.reference,strict=True)])
        result.append({'key':row.key,'history':row.history,'selected':picks,'scores':scores,
                       'nll':float(nll),'values':row.exact.tolist()})
    return result


def summarize(rows, base):
    if [r['key'] for r in rows]!=[r['key'] for r in base]:
        raise ValueError('Calibration changed the original development frame identities')
    scores = {}
    for rate in map(str,NOISE):
        new = np.asarray([[r['scores'][rate][m] for m in METHODS] for r in rows])
        old = np.asarray([[r['scores'][rate][m] for m in METHODS] for r in base])
        same_read = (new-old)[:,0]
        scores[rate] = {'accuracy':dict(zip(METHODS,new.mean(axis=0).tolist(),strict=True)),
                        'gain':dict(zip(METHODS,(new-old).mean(axis=0).tolist(),strict=True)),
                        'fixed_improved':int((same_read>1e-12).sum()),
                        'fixed_regressed':int((same_read< -1e-12).sum()),
                        'fixed_improved_dialogues':len({r['key'][0] for r,d in zip(rows,same_read,strict=True) if d>1e-12})}
    return {'frame_average_slot_nll':float(np.mean([r['nll'] for r in rows])), 'scores':scores,
            'all_fields_wrong':sum(max(r['values'])<=1e-12 for r in rows)}


def run(paths):
    previous = json.loads(paths.prior.read_bytes())
    archived = json.loads(paths.archived.read_bytes())
    if archived['prior']!=sha(paths.prior):
        raise ValueError('The fixed addresses refer to different SGD calibration settings')
    train,_,train_manifest = read_split(paths.data/'train')
    dev,_,dev_manifest = read_split(paths.data/'dev')
    if [train_manifest,dev_manifest]!=previous['datasets'][:2]:
        raise ValueError('The pilot requires the frozen SGD train and development files')
    if {noisy.fingerprint(d) for d in train} & {noisy.fingerprint(d) for d in dev}:
        raise ValueError('Training and development contain the same complete transcript')
    hasher, reader, text_fit = fit_reader(train)
    training = list(plans(train,hasher,reader))
    development = list(plans(dev,hasher,reader))
    print('frozen text reader',text_fit,flush=True)
    plain, edit_fit = local.fit_transitions(training)
    terminal, terminal_fit = fit_terminal(training)
    print('composed training likelihood',terminal_fit,flush=True)
    query, query_fit = fit_query(training,previous['floor']['floor'])
    print('one-read training likelihood',query_fit,flush=True)
    fixed = {tuple(r['key']):(tuple(map(tuple,r['history'])),r['picks']['robust']) for r in archived['records']}
    original = {tuple(r['key']):r for r in archived['records']}
    if len(fixed)!=len(archived['records']):
        raise ValueError('The fixed-address archive contains duplicate frames')
    arms = {'original': None,'edit_likelihood':plain,'terminal_likelihood':terminal,
            'half_terminal_likelihood':.5*(IDENTITY+terminal),'query_likelihood':query}
    ledgers, result = {}, {}
    for name,params in arms.items():
        rows = panel(training,development,previous['floor']['floor'],fixed,previous['winner']['setting'],params)
        if name=='original':
            if len(rows)!=len(fixed):
                raise ValueError('The fixed-address archive has mismatched coverage')
            for row in rows:
                old = original[row['key']]
                np.testing.assert_allclose(row['values'],old['read_values'],rtol=0.,atol=1e-12)
                if row['selected']['refit_robust']!=old['picks']['robust']:
                    raise ValueError('The original refit changed a fixed development decision')
        ledgers[name] = rows
        result[name] = {'parameters':None if params is None else params.tolist(),
                        **summarize(rows,ledgers['original'])}
        print(name, json.dumps(result[name]),flush=True)
    atomic_json(paths.output,{'frames':len(fixed),'training':{'reader':text_fit,'edit':edit_fit,'terminal':terminal_fit,
                                                             'query':query_fit},
                              'arms':result,'records':ledgers,'inputs':{p:sha(getattr(paths,p)) for p in ('prior','archived')},
                              'source':sha(__file__)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','prior','archived','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
