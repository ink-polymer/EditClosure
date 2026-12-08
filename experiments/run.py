"""Run preparation, learned encoding, strict one-step training, and evaluation.

python -m experiments.run --config experiments/configs/smoke.json --output RUN
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import sys
import time
import traceback
import zipfile
import platform

import numpy as np
import torch
import torch.nn.functional as F

from .data import (Program,apply_edit,build_data,context_text,digest,edit_text,evaluate,
                   rule_targets,sample_case)
from .io import (append_event,atomic_json,atomic_torch,choose_device,restore_rng,rng_state,
                 seed_all,seed_lock,sha,source_manifest,sync,sync_parent,versions,atomic_binary,read_frozen_run)
from .metrics import TrajectoryMetrics,law_result,one_step_scores
from .checks import require
from .lifecycle import CheckpointedStop,PAUSE_EXIT_CODE,publish_pause
from .integrity import (identity,model_digest,read_checkpoint,completion,evaluation_identity,evaluation_case_plan,
                        read_evaluation_cases,validate_resources,
                        validate_evaluation,validate_trajectory,validate_laws,record_digest,model_layout,SCHEMA,RESOURCE_FIELDS,
                        checkpoint_record,load_parameters,validate_initialization,validate_selected_resume,
                        selection_binding,teacher_cache_identity,CELLS,schedules as evaluation_schedules)
from .models import DSLTokenizer,MemoryModel,StateUpdater,CopyUpdater,tensor_storage_bytes,trainable_count,trainable_state

METHODS={'recurrent':(False,False),'preserve':(True,False),
         'align':(False,True),'preserve_align':(True,True)}


def sample_queries(truth,before,n,k,rng):
    changed=[i for i in range(n) if truth[i]!=before[i]]
    same=[i for i in range(n) if truth[i]==before[i]]
    if changed and same:
        # Randomize the odd sample's bucket; k=1 must still supervise changes.
        # Even budgets retain their original sampling and RNG stream exactly.
        changed_count=k//2+(rng.randrange(2) if k%2 else 0)
        return rng.choices(changed,k=changed_count)+rng.choices(same,k=k-changed_count)
    return rng.choices(range(n),k=k)


def instruction_tensors(edits,device):
    # old_private is NEVER forwarded, including when it is present in the data.
    return (torch.tensor([e['index'] for e in edits],device=device),
            torch.tensor([e['new'] for e in edits],device=device),
            torch.tensor([e.get('old_public',2) for e in edits],device=device))


def apply_updater(updater,state,edits,meter):
    with meter.scope('update'):
        return updater(state,*instruction_tensors(edits,state.device))


def make_core(cfg,seed,device,allow_download):
    seed_all(seed,device);return MemoryModel(cfg['model'],allow_download).to(device)


def restore_encoder(cfg,seed,device,path,allow_download,data_sha=None):
    record=torch.load(path,map_location='cpu',weights_only=False)
    require(isinstance(record.get('identity'),dict), 'Legacy checkpoint requires explicit migration')
    expected=identity(cfg,data_sha or record['identity']['data_sha256'],seed,'encoder')
    checkpoint_record(record,expected)
    core=make_core(cfg,seed,device,allow_download)
    require(record['model_layout']==model_layout(core),'Checkpoint model layout mismatch')
    load_parameters(core,record['model'],trainable_only=True)
    return core,record


def pack_checkpoint(record,ident,model):
    result={**record,'identity':ident,'model_sha256':model_digest(record['model']),
            'kind':'resume' if 'optimizer' in record else 'selected','model_layout':model_layout(model)}
    result['record_sha256']=record_digest(result)
    return result


def encoder_optimizer(core,cfg):
    train=cfg['train'];kwargs={'lr':train['encoder_lr'],'weight_decay':train['weight_decay']}
    if 'encoder_backbone_lr' not in train:
        return torch.optim.AdamW([p for p in core.parameters() if p.requires_grad],**kwargs)
    backbone=[p for n,p in core.named_parameters() if p.requires_grad and n.startswith('backbone.')]
    heads=[p for n,p in core.named_parameters() if p.requires_grad and not n.startswith('backbone.')]
    return torch.optim.AdamW([{'params':backbone,'lr':train['encoder_backbone_lr']},{'params':heads}],**kwargs)


def initialize_encoder(core,cfg,data,seed,out):
    """Explicit parameter transfer into a NEW run; never import progress/Adam/RNG."""
    spec=cfg['train'].get('encoder_initialization')
    if spec is None:return
    path=Path(spec['checkpoint']);require(sha(path)==spec['sha256'],'Initializer checksum mismatch')
    source=Path(spec['source_run']);old,_,old_data,_=read_frozen_run(source)
    require(cfg['protocol']==old['config']['protocol'],'Initializer information protocol differs')
    for split in ('train','validation'):
        require(digest(data['splits'][split])==digest(old_data['splits'][split]),'Initializer training/validation templates differ')
    expected=identity(old['config'],old_data['sha256'],seed,'encoder',source_sha=digest(old['source_sha256']),schema_version=old.get('schema_version',1))
    require(expected['schema_version']>=3,'Initializer needs a full selected checkpoint capsule')
    record=checkpoint_record(torch.load(path,map_location='cpu',weights_only=False),expected)
    require(sha(path)==spec['sha256'],'Initializer changed while reading')
    parameters=trainable_state(core);require(set(parameters)==set(record['model']),'Initializer parameter names differ')
    reset_slots=core.node_state and old['config']['model'].get('state_layout','latent_slots')!='node_predictions'
    reset={'rule_slots','value_slots'} if reset_slots else set()
    mapped={name:(parameters[name] if name in reset else record['model'][name]) for name in parameters}
    load_parameters(core,mapped,trainable_only=True)
    old_done=source/f'seed_{seed}/encoder/complete.json'
    prior=completion(source,old['config'],old_data,seed) if old_done.exists() else {}
    receipt={'policy':spec,'source_identity':record['identity'],'selected_source_step':record['step'],
             'source_model_sha256':record['model_sha256'],'new_initial_model_sha256':model_digest(trainable_state(core)),
             'training_template_sha256':digest(data['splits']['train']),'validation_template_sha256':digest(data['splits']['validation']),
             'reset_slot_biases':sorted(reset),'optimizer_steps_imported':0,'rng_imported':False,
             'prior_training_steps':prior.get('steps'),'prior_training_seconds':prior.get('elapsed_seconds'),
             'note':'New development run. Prior training cost is shared initialization, additional to this run.'}
    if (out/'initialization.json').exists():
        require(json.loads((out/'initialization.json').read_text())==receipt,'Existing initialization receipt differs')
    else:atomic_json(out/'initialization.json',receipt)


def stage1_batch(core,entries,cfg,rng,validation=False):
    b=cfg['train']['encoder_batch'];q=cfg['train']['queries']
    cases=[sample_case(rng.choice(entries),rng,1,cfg['protocol']) for _ in range(b)]
    programs=[c['program'] for c in cases];xs=[c['initial'] for c in cases]
    state=core.encode(programs,xs)
    all_nodes=cfg['train'].get('encoder_query_policy','sampled')=='all_nodes'
    if all_nodes:
        width=max(p.n for p in programs)
        queries=[list(range(p.n))+[0]*(width-p.n) for p in programs]
        valid=torch.tensor([[j<p.n for j in range(width)] for p in programs],device=core.device)
    else:queries=[[rng.randrange(p.n) for _ in range(q)] for p in programs];valid=None
    qt=torch.tensor(queries,device=core.device)
    truth=[evaluate(p,x) for p,x in zip(programs,xs)]
    labels=torch.tensor([[v[j] for j in qs] for v,qs in zip(truth,queries)],device=core.device)
    def ce(logits,targets):
        if valid is None:return F.cross_entropy(logits.flatten(0,1),targets.flatten())
        losses=F.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction='none').reshape_as(valid)
        return (losses*valid).sum()/valid.sum()
    logits=core.read(state,qt);loss=ce(logits,labels)
    # Reconstruction labels are derived from model-visible P, identical for all methods.
    target=torch.tensor([[rule_targets(p,j,cfg['model']['max_nodes']) for j in qs]
                         for p,qs in zip(programs,queries)],device=core.device)
    rules=core.reconstruct_rules(state,qt)
    rule_loss=sum(ce(head,target[:,:,i]) for i,head in enumerate(rules))/3
    direct_queries=([[rng.randrange(p.n) for _ in range(q)] for p in programs] if all_nodes else queries)
    contexts=[];direct_labels=[]
    for c,qs in zip(cases,direct_queries):
        p=c['program'];x=c['initial'];e=c['edits'][0]
        if rng.randrange(2):
            contexts.append(context_text(p,x)+'\n'+edit_text(e['index'],e['new'],e.get('old_public')))
            v=evaluate(p,apply_edit(x,e['index'],e['new']))
        else:contexts.append(context_text(p,x));v=evaluate(p,x)
        direct_labels.append([v[j] for j in qs])
    direct=core.direct(contexts,torch.tensor(direct_queries,device=core.device))
    direct_loss=F.cross_entropy(direct.flatten(0,1),torch.tensor(direct_labels,device=core.device).flatten())
    total=loss+cfg['train']['rule_weight']*rule_loss+cfg['train']['direct_weight']*direct_loss
    return total,{'task_loss':float(loss.detach()),'rule_loss':float(rule_loss.detach()),'direct_loss':float(direct_loss.detach()),
                  'state_supervision_events':int(valid.sum()) if valid is not None else labels.numel()}


def encoder_validation(core,data,cfg):
    rng=random.Random(cfg['data_seed']+701)
    core.eval();losses=[]
    with torch.no_grad():
        for _ in range(cfg['train']['validation_batches']):
            loss,parts=stage1_batch(core,data['splits']['validation'],cfg,rng,True)
            value=parts['task_loss'] if cfg['train'].get('encoder_selection','composite')=='state_task' else float(loss)
            if not math.isfinite(value):raise FloatingPointError('Non-finite encoder validation loss')
            losses.append(value)
    return sum(losses)/len(losses)


def stop_requested(root):return (root/'STOP').exists()


def ensure_running(root,stage,save=None,artifact=None,step=None):
    if stop_requested(root):
        if save is not None:save()
        raise CheckpointedStop(stage,artifact,step)



def publish_validation_checkpoint(directory, selected, save_resume):
    """Stage the selection, commit resume progress, then publish the selection."""
    pending=directory/'best.pending.pt'
    atomic_torch(pending,selected)
    save_resume()
    pending.replace(directory/'best.pt')
    sync_parent(directory/'best.pt')


def recover_validation_checkpoint(directory, resume, ident, validate_every, max_steps):
    best=directory/'best.pt'
    selected=validate_selected_resume(best,resume,ident,validate_every,max_steps,allow_pending=True)
    if selected is not None and selected!=best:
        selected.replace(best)
        sync_parent(best)


def train_encoder(cfg,data,root,seed,device,allow_download):
    ensure_running(root,'encoder_entry')
    out=root/f'seed_{seed}'/'encoder';out.mkdir(parents=True,exist_ok=True)
    ident=identity(cfg,data['sha256'],seed,'encoder')
    if (out/'complete.json').exists():
        completion(root,cfg,data,seed);read_checkpoint(out/'best.pt',ident);return out/'best.pt'
    has_resume=(out/'last.pt').is_file()
    require(has_resume or not (out/'best.pt').exists(),'Selected checkpoint exists without resume progress')
    if has_resume:validate_initialization(root,cfg,data,seed)
    core=make_core(cfg,seed,device,allow_download)
    if not has_resume:initialize_encoder(core,cfg,data,seed,out)
    opt=encoder_optimizer(core,cfg)
    rng=random.Random(seed+300);step=0;best=float('inf');elapsed=0.
    selected_checkpoint=None
    if has_resume:
        old=read_checkpoint(out/'last.pt',ident,core,trainable_only=True,resume=True,max_steps=cfg['train']['encoder_steps'],optimizer=opt)
        recover_validation_checkpoint(out,old,ident,cfg['train']['validate_every'],cfg['train']['encoder_steps'])
        selected_checkpoint=old.get('selected_checkpoint')
        opt.load_state_dict(old['optimizer'])
        step=old['step'];best=old['best'];rng.setstate(old['sampling_rng']);restore_rng(old['rng'],device);elapsed=old['elapsed_seconds']
        core.meter.counts.update(old.get('meter',{}))
    started=time.perf_counter()
    def save_last():
        atomic_torch(out/'last.pt',pack_checkpoint({'model':trainable_state(core),'optimizer':opt.state_dict(),'step':step,'best':best,
             'selected_checkpoint':selected_checkpoint,
             'rng':rng_state(device),'sampling_rng':rng.getstate(),'elapsed_seconds':elapsed+time.perf_counter()-started,'meter':core.meter.snapshot()},ident,core))
    for next_step in range(step+1,cfg['train']['encoder_steps']+1):
        ensure_running(root,'encoder',save_last if step else None,out/'last.pt' if step else None,step or None)
        core.train();opt.zero_grad(set_to_none=True)
        loss,parts=stage1_batch(core,data['splits']['train'],cfg,rng)
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite encoder training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(core.parameters(),1.,error_if_nonfinite=True);opt.step();step=next_step
        if step%cfg['train']['log_every']==0:append_event(out/'train.jsonl',{'step':step,'loss':float(loss.detach()),**parts})
        if step%cfg['train']['validate_every']==0 or step==cfg['train']['encoder_steps']:
            val=encoder_validation(core,data,cfg)
            append_event(out/'train.jsonl',{'step':step,'validation_loss':val,'selection':'ID validation; initial/one-correction supervision only',
                                           'selection_objective':cfg['train'].get('encoder_selection','composite')})
            if val<best:
                best=val
                selected=pack_checkpoint({'model':trainable_state(core),'step':step,'validation_loss':val},ident,core)
                selected_checkpoint=selection_binding(selected)
                publish_validation_checkpoint(out,selected,save_last)
            else:
                save_last()
            print(json.dumps({'stage':'encoder','seed':seed,'step':step,'val':val}),flush=True)
        ensure_running(root,'encoder',save_last,out/'last.pt',step)
    sync(device)
    atomic_json(out/'complete.json',{'identity':ident,'status':'complete','best_validation_loss':best,'best_checkpoint_sha256':sha(out/'best.pt'),'last_checkpoint_sha256':sha(out/'last.pt'),
        'seed':seed,'steps':cfg['train']['encoder_steps'],'trainable_parameters':trainable_count(core),
        'elapsed_seconds':elapsed+time.perf_counter()-started,'meter':core.meter.snapshot(),
        'initialization_sha256':sha(out/'initialization.json') if (out/'initialization.json').exists() else None})
    return out/'best.pt'


def validate_teacher_items(items,cases,cfg):
    require(isinstance(items,list) and bool(items) and len(items)==len(cases),'Teacher-cache case coverage mismatch')
    c=cfg['model'];shape=(cfg['train']['horizon']+1,c['rule_slots']+c['value_slots'],c['state_dim'])
    for item,case in zip(items,cases):
        p=case['program'];x=case['initial'];truth=[evaluate(p,x)]
        for edit in case['edits']:
            x=apply_edit(x,edit['index'],edit['new']);truth.append(evaluate(p,x))
        require(item['program_id']==case['program_id'] and type(item['n']) is int and item['n']==p.n and
                item['edits']==case['edits'] and item['truth']==truth,'Teacher-cache case/order/label mismatch')
        require(all(type(v) is int for row in item['truth'] for v in row),'Invalid teacher-cache labels')
        z=item['z']
        require(isinstance(z,torch.Tensor) and z.shape==shape and z.dtype==torch.float32 and
                bool(torch.isfinite(z).all()),'Invalid teacher-cache state tensor')


def validate_teacher_resources(record,seconds_key):
    seconds=record.get(seconds_key)
    require(type(seconds) in (int,float) and math.isfinite(seconds) and seconds>=0,'Invalid teacher-cache time')
    meter=record.get('meter')
    require(isinstance(meter,dict) and all(isinstance(k,str) and type(v) is int and v>=0 for k,v in meter.items()),
            'Invalid teacher-cache meter')


def build_teacher_cache(core,data,cfg,seed,path,encoder_path,stop_root=None):
    path=Path(path);stop_root=Path(stop_root) if stop_root is not None else path.parent
    ensure_running(stop_root,'teacher_cache_entry')
    expected=teacher_cache_identity(cfg,data,seed,sha(encoder_path),digest(source_manifest()))
    rng=random.Random(seed+500);cases=[]
    for entry in data['splits']['train']:
        for _ in range(cfg['data']['examples_per_program']):cases.append(sample_case(entry,rng,cfg['train']['horizon'],cfg['protocol']))
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=False)
        require(old['identity']==expected,'Teacher cache identity mismatch')
        validate_teacher_items(old['items'],cases,cfg);validate_teacher_resources(old,'encoding_seconds')
        require(old['items_sha256']==cache_items_digest(old['items']), 'Teacher cache payload checksum mismatch')
        return old
    core.freeze()
    parts=path.with_suffix('.parts');parts.mkdir(parents=True,exist_ok=True)
    items=[];seconds=0.;meter=Counter();offset=0
    for part in sorted(parts.glob('part_*.pt')):
        saved=torch.load(part,map_location='cpu',weights_only=False)
        require(saved['identity']==expected and saved['start']==offset, 'Teacher-cache chunk identity/coverage mismatch')
        validate_teacher_items(saved['items'],cases[offset:offset+len(saved['items'])],cfg);validate_teacher_resources(saved,'seconds')
        require(saved['items'] and saved['items_sha256']==cache_items_digest(saved['items']), 'Teacher-cache chunk checksum mismatch')
        items.extend(saved['items']);offset=len(items);seconds+=saved['seconds'];meter.update(saved['meter'])
    require(offset<=len(cases),'Too many cached examples')
    batch=cfg['train']['encoder_batch'];pending=[];part_start=offset;part_seconds=0.;part_meter=Counter()
    def flush():
        nonlocal pending,part_start,part_seconds,part_meter
        if not pending:return
        record={'identity':expected,'start':part_start,'items':pending,'seconds':part_seconds,
                'meter':dict(part_meter),'items_sha256':cache_items_digest(pending)}
        validate_teacher_items(pending,cases[part_start:part_start+len(pending)],cfg);validate_teacher_resources(record,'seconds')
        atomic_torch(parts/f'part_{part_start:08d}.pt',record)
        items.extend(pending);part_start=len(items);pending=[];part_seconds=0.;part_meter=Counter()
    try:
        with torch.no_grad():
            for start in range(offset,len(cases),batch):
                ensure_running(stop_root,'teacher_cache')
                group=cases[start:start+batch];ps=[c['program'] for c in group];xs=[c['initial'] for c in group]
                before=core.meter.counts.copy();began=time.perf_counter()
                zs=[core.encode(ps,xs).cpu()];ensure_running(stop_root,'teacher_cache')
                truths=[[evaluate(p,x)] for p,x in zip(ps,xs)]
                for t in range(cfg['train']['horizon']):
                    ensure_running(stop_root,'teacher_cache')
                    xs=[apply_edit(x,c['edits'][t]['index'],c['edits'][t]['new']) for c,x in zip(group,xs)]
                    zs.append(core.encode(ps,xs).cpu())
                    for i,(p,x) in enumerate(zip(ps,xs)):truths[i].append(evaluate(p,x))
                duration=time.perf_counter()-began;delta=core.meter.counts-before
                part_seconds+=duration;seconds+=duration;part_meter.update(delta);meter.update(delta)
                for i,c in enumerate(group):
                    pending.append({'z':torch.stack([z[i] for z in zs]).clone(),'truth':truths[i],
                                    'edits':c['edits'],'program_id':c['program_id'],'n':c['program'].n})
                if len(pending)>=max(batch,64):flush()
                ensure_running(stop_root,'teacher_cache')
    except CheckpointedStop:
        flush()
        progress=parts/'progress.json';atomic_json(progress,{'identity':expected,'completed_examples':len(items)},replace=True)
        raise CheckpointedStop('teacher_cache',progress)
    flush()
    require(len(items)==len(cases),'Incomplete teacher cache')
    result={'identity':expected,'items':items,'encoding_seconds':seconds,'meter':dict(meter),
            'items_sha256':cache_items_digest(items),
            'note':'Shared offline training targets; completed chunks resume without re-encoding.'}
    atomic_torch(path,result);return result


def cache_items_digest(items):
    return digest([{'program_id':v['program_id'],'n':v['n'],'edits':v['edits'],'truth':v['truth'],
                    'z_sha256':model_digest({'z':v['z']})} for v in items])


def updater_loss(core,updater,items,cfg,rng,align):
    z=torch.stack([item['z'][0] for item in items]).to(core.device)
    total=z.new_tensor(0.);task_total=0.;align_total=0.;k=cfg['train']['horizon']
    for t in range(k):
        z=apply_updater(updater,z,[item['edits'][t] for item in items],core.meter)
        qs=[sample_queries(item['truth'][t+1],item['truth'][t],item['n'],cfg['train']['queries'],rng) for item in items]
        qt=torch.tensor(qs,device=core.device)
        targets=torch.tensor([[item['truth'][t+1][j] for j in row] for item,row in zip(items,qs)],device=core.device)
        task=F.cross_entropy(core.read(z,qt).flatten(0,1),targets.flatten())
        # Computed for EVERY method; only the loss coefficient differs.
        target_z=torch.stack([item['z'][t+1] for item in items]).to(core.device)
        closure=F.mse_loss(z,target_z)
        total=total+task+(cfg['train']['alignment_weight'] if align else 0.)*closure
        task_total+=float(task.detach());align_total+=float(closure.detach())
    return total/k,{'task_loss':task_total/k,'alignment_loss':align_total/k,'U_calls_per_example':k}


def updater_validation(core,updater,data,cfg,seed):
    rng=random.Random(seed+804);updater.eval();losses=[]
    with torch.no_grad():
        for _ in range(cfg['train']['validation_batches']):
            cases=[sample_case(rng.choice(data['splits']['validation']),rng,1,cfg['protocol']) for _ in range(cfg['train']['update_batch'])]
            ps=[c['program'] for c in cases];xs=[c['initial'] for c in cases]
            state=core.encode(ps,xs);state=apply_updater(updater,state,[c['edits'][0] for c in cases],core.meter)
            qs=[];ys=[]
            for c in cases:
                p=c['program'];x=c['initial'];e=c['edits'][0];before=evaluate(p,x);after=evaluate(p,apply_edit(x,e['index'],e['new']))
                row=sample_queries(after,before,p.n,cfg['train']['queries'],rng);qs.append(row);ys.append([after[j] for j in row])
            pred=core.read(state,torch.tensor(qs,device=core.device))
            value=float(F.cross_entropy(pred.flatten(0,1),torch.tensor(ys,device=core.device).flatten()))
            if not math.isfinite(value):raise FloatingPointError('Non-finite updater validation loss')
            losses.append(value)
    return sum(losses)/len(losses)


def train_updater(cfg,data,root,seed,method,device,encoder_path,allow_download):
    ensure_running(root,'updater_entry')
    encoder_path=Path(encoder_path)
    require(encoder_path.name=='best.pt' and encoder_path.parent.name=='encoder' and encoder_path.parents[1].name==f'seed_{seed}',
            'Updater needs the selected checkpoint of the declared encoder seed')
    completion(encoder_path.parents[2],cfg,data,seed)
    from .quality import require_quality
    require_quality(root,cfg,data,seed)
    out=root/f'seed_{seed}'/method;out.mkdir(parents=True,exist_ok=True)
    ident=identity(cfg,data['sha256'],seed,'updater',method,sha(encoder_path))
    if (out/'complete.json').exists():
        completion(root,cfg,data,seed,method);read_checkpoint(out/'best.pt',ident);return out/'best.pt'
    has_resume=(out/'last.pt').is_file()
    require(has_resume or not (out/'best.pt').exists(),'Selected checkpoint exists without resume progress')
    core,_=restore_encoder(cfg,seed,device,encoder_path,allow_download,data['sha256']);core.freeze()
    cache=build_teacher_cache(core,data,cfg,seed,root/f'seed_{seed}'/'teacher_cache.pt',encoder_path,root)
    seed_all(seed+900,device)
    updater=StateUpdater(cfg['model'],core.meter).to(device);updater.preserve=METHODS[method][0]
    initial_hash=digest({k:hash_tensor(v) for k,v in updater.state_dict().items()})
    opt=torch.optim.AdamW(updater.parameters(),lr=cfg['train']['update_lr'],weight_decay=cfg['train']['weight_decay'])
    rng=random.Random(seed+1000);step=0;best=float('inf');elapsed=0.
    selected_checkpoint=None
    core.meter.counts.clear()
    if has_resume:
        old=read_checkpoint(out/'last.pt',ident,updater,resume=True,max_steps=cfg['train']['update_steps'],optimizer=opt)
        recover_validation_checkpoint(out,old,ident,cfg['train']['validate_every'],cfg['train']['update_steps'])
        selected_checkpoint=old.get('selected_checkpoint')
        opt.load_state_dict(old['optimizer']);step=old['step'];best=old['best']
        rng.setstate(old['sampling_rng']);restore_rng(old['rng'],device);elapsed=old['elapsed_seconds']
        core.meter.counts.update(old.get('meter',{}))
    started=time.perf_counter()
    def save_last():
        atomic_torch(out/'last.pt',pack_checkpoint({'model':updater.state_dict(),'optimizer':opt.state_dict(),'step':step,'best':best,
          'selected_checkpoint':selected_checkpoint,
          'rng':rng_state(device),'sampling_rng':rng.getstate(),'elapsed_seconds':elapsed+time.perf_counter()-started,'meter':core.meter.snapshot()},ident,updater))
    for next_step in range(step+1,cfg['train']['update_steps']+1):
        ensure_running(root,'updater',save_last if step else None,out/'last.pt' if step else None,step or None)
        updater.train();opt.zero_grad(set_to_none=True)
        items=rng.choices(cache['items'],k=cfg['train']['update_batch'])
        loss,parts=updater_loss(core,updater,items,cfg,rng,METHODS[method][1])
        if not torch.isfinite(loss):raise FloatingPointError('Non-finite updater loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(updater.parameters(),1.,error_if_nonfinite=True);opt.step();step=next_step
        if step%cfg['train']['log_every']==0:append_event(out/'train.jsonl',{'step':step,'loss':float(loss.detach()),**parts})
        if step%cfg['train']['validate_every']==0 or step==cfg['train']['update_steps']:
            val=updater_validation(core,updater,data,cfg,seed)
            append_event(out/'train.jsonl',{'step':step,'validation_loss':val,'selection':'Only ONE update on ID validation; no long/OOD checkpoint selection'})
            if val<best:
                best=val
                selected=pack_checkpoint({'model':updater.state_dict(),'step':step,'validation_loss':val},ident,updater)
                selected_checkpoint=selection_binding(selected)
                publish_validation_checkpoint(out,selected,save_last)
            else:
                save_last()
            print(json.dumps({'stage':method,'seed':seed,'step':step,'val':val}),flush=True)
        ensure_running(root,'updater',save_last,out/'last.pt',step)
    sync(device)
    atomic_json(out/'complete.json',{'identity':ident,'status':'complete','seed':seed,'method':method,'trainable_parameters':trainable_count(updater),
          'initial_updater_sha256':initial_hash,'encoder_sha256':sha(encoder_path),'teacher_identity':cache['identity'],
          'regime':'strict_one_transition' if cfg['train']['horizon']==1 else f'rollout_K{cfg["train"]["horizon"]}',
          'training_transitions':cfg['train']['update_steps']*cfg['train']['update_batch']*cfg['train']['horizon'],
          'query_supervision_events':cfg['train']['update_steps']*cfg['train']['update_batch']*cfg['train']['horizon']*cfg['train']['queries'],
          'best_validation_loss':best,'best_checkpoint_sha256':sha(out/'best.pt'),'last_checkpoint_sha256':sha(out/'last.pt'),
          'elapsed_seconds':elapsed+time.perf_counter()-started,'meter':core.meter.snapshot()})
    return out/'best.pt'


def hash_tensor(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def query_batches(core,n,rng):
    order=list(range(n));rng.shuffle(order)
    for start in range(0,n,core.cfg['query_batch']):yield order[start:start+core.cfg['query_batch']]


def read_all(core,state,n,rng,kind='state'):
    pred=[None]*n
    for row in query_batches(core,n,rng):
        if kind=='cache':logits=core.query_context_cache_many(state,row)
        elif kind=='history':logits=core.direct([state],torch.tensor([row],device=core.device))[0]
        else:logits=core.read(state,torch.tensor([row],device=core.device))[0]
        require(isinstance(logits,torch.Tensor) and logits.shape==(len(row),2) and
                logits.is_floating_point(),'Malformed query logits')
        require(bool(torch.isfinite(logits).all()),'Non-finite query logits')
        for j,value in zip(row,logits.argmax(-1).cpu().tolist()):pred[j]=value
    return pred


def current_memory_bytes(method,state,p,x,history):
    if method=='symbolic':return len(context_text(p,x).encode())+p.n # explicit upper-bound reference
    if method=='cached_context':return tensor_storage_bytes(state)+16
    if method=='history_no_cache':return len(history.encode())
    if method=='fresh_direct':return len(state.encode())
    extra=len(context_text(p,x).encode()) if method=='fresh_reencode' else 0
    return tensor_storage_bytes(state)+extra


def eval_laws(core,updater,p,x,cfg,rng):
    if cfg['protocol']=='flip_only':return {'skipped':'Absolute-assignment laws are not legal under a guaranteed-flip promise'}
    i,j=rng.sample(range(p.roots),2);a=rng.randrange(2);b=rng.randrange(2)
    laws={'noop':([ (i,x[i]) ],[]),'repeat':([(i,a),(i,a)],[(i,a)]),
          'overwrite':([(i,a),(i,b)],[(i,b)]),'commute':([(i,a),(j,b)],[(j,b),(i,a)]),
          'restore':([(i,a),(i,x[i])],[])}
    result={};initial=core.encode([p],[x])
    for name,(left,right) in laws.items():
        predictions=[];truths=[]
        for edits in (left,right):
            z=initial.clone();current=list(x)
            for target,new in edits:
                e={'index':target,'new':new}
                if cfg['protocol']=='old_new':e['old_public']=current[target]
                z=apply_updater(updater,z,[e],core.meter);current[target]=new
            predictions.append(read_all(core,z,p.n,rng));truths.append(evaluate(p,current))
        require(truths[0]==truths[1], 'Invalid law oracle')
        result[name]={**law_result(*predictions,truths[0]),'left_answers':predictions[0],
                      'right_answers':predictions[1],'oracle_answers':truths[0],'left_edits':left,'right_edits':right}
    return result


def evaluation_case_seed(cfg,entry,schedule):
    return int(digest([cfg['data_seed'],entry['id'],schedule])[:12],16)


def evaluation_summary(cfg,ident,records,costs,laws,raw_shards,resources):
    return {'identity':ident,'status':'complete','evidence_class':cfg['evidence_class'],
            'method':ident['method'],'seed':ident['seed'],'protocol':cfg['protocol'],
            'regime':'strict_one_transition' if cfg['train']['horizon']==1 else f'rollout_K{cfg["train"]["horizon"]}',
            'encoder_sha256':ident['encoder_sha256'],'data_sha256':ident['data_sha256'],
            'records':records,'laws':laws,'costs':costs,'raw_shards':raw_shards,
            'cost_notes':['All-node auditing queries are all counted; these are not one-query deployment latency measurements.',
                          'Query timing includes score-shape/finite checks and answer decoding.',
                          'Forward FLOPs are architecture-formula estimates, not exact profiler measurements.',
                          'Tensor state bytes count shared underlying storage once. Text references and cache growth are charged.',
                          'CPU RSS is a cumulative process high-water mark, not a method-specific allocation peak.',
                          'Cached-context query cloning is included in query timing and transient device peak memory.',
                          'Auxiliary algebraic-law checks are timed and metered separately from trajectory inference.',
                          'Symbolic-reference byte counts are serialized program/value payloads, not complete Python object RSS.'],
            **resources}


def publish_evaluation_summary(root,dest,result):
    ensure_running(root,'evaluation_finalize')
    atomic_json(dest,result)
    print(json.dumps({'stage':'evaluation','method':result['method'],'seed':result['seed'],
                      'records':len(result['records'])}),flush=True)


def evaluate_method(cfg,data,root,seed,method,device,encoder_path,allow_download):
    ensure_running(root,'evaluation_entry')
    from .quality import require_quality
    require_quality(root,cfg,data,seed)
    completion(root,cfg,data,seed)
    if method in METHODS:completion(root,cfg,data,seed,method)
    out=root/f'seed_{seed}'/'evaluation';out.mkdir(parents=True,exist_ok=True)
    dest=out/f'{method}.json';ident=evaluation_identity(root,cfg,data,seed,method)
    if dest.exists():
        validate_evaluation(root,cfg,data,seed,method,json.loads(dest.read_text()),True);return
    shard_dir=out/(method+'_shards')
    measurement_path=shard_dir/f'{method}_measurements.json'
    plan=evaluation_case_plan(cfg,data,seed,method)
    existing={str(p.relative_to(root)) for p in shard_dir.glob('*.json') if p!=measurement_path}
    if measurement_path.exists():
        payload=measurement_path.read_bytes()
        measured=json.loads(payload)
        require(ident['schema_version']>=3 and isinstance(measured,dict) and measured.get('identity')==ident,
                'Stale resource measurement identity')
        case_hashes=measured.get('raw_case_hashes')
        require(isinstance(case_hashes,dict) and set(case_hashes)==set(plan)==existing,
                'Resource ledger case coverage mismatch')
        resources=measured.get('resources')
        require(isinstance(resources,dict) and set(resources)==set(RESOURCE_FIELDS),'Malformed resource measurement headers')
        records,costs,laws=read_evaluation_cases(root,cfg,seed,method,plan,case_hashes,ident,
                                                before_case=lambda:ensure_running(root,'evaluation_finalize'))
        raw_shards={**case_hashes,str(measurement_path.relative_to(root)):hashlib.sha256(payload).hexdigest()}
        result=evaluation_summary(cfg,ident,records,costs,laws,raw_shards,resources)
        validate_resources(root,cfg,data,seed,method,result,measured,ident['schema_version'])
        publish_evaluation_summary(root,dest,result)
        return
    require(existing<=set(plan),'Unexpected evaluation shard files')
    require(sha(encoder_path)==ident['encoder_sha256'],'Evaluation input encoder mismatch')
    core,_=restore_encoder(cfg,seed,device,encoder_path,allow_download,data['sha256']);core.freeze()
    if method=='cached_context' and not core.backbone.causal:raise ValueError('cached_context requires the causal HF backend')
    updater=None
    if method in METHODS:
        updater=StateUpdater(cfg['model'],core.meter).to(device)
        read_checkpoint(root/f'seed_{seed}'/method/'best.pt',identity(cfg,data['sha256'],seed,'updater',method,sha(encoder_path)),updater)
        updater.preserve=METHODS[method][0];updater.eval()
    elif method=='copy':updater=CopyUpdater()
    shard_dir.mkdir(exist_ok=True)
    records=[];laws=[];costs=[]
    horizons=cfg['evaluation']['horizons'];maximum=max(horizons)
    schedules=evaluation_schedules(cfg)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for cell in ('id','structure','size','joint'):
            for number,entry in enumerate(data['splits'][cell]):
                for schedule in schedules:
                    ensure_running(root,'evaluation')
                    shard_path=shard_dir/f'{cell}_{entry["id"]}_{schedule}.json'
                    if shard_path.exists():
                        shard=json.loads(shard_path.read_text())
                        validate_trajectory(shard,entry,cfg,seed,method,cell,schedule,number,ident)
                        records.extend(shard['records']);costs.append(shard['cost'])
                        continue
                    record_start=len(records)
                    # Same program, initial values, edits and questions for every method.
                    seed_case=evaluation_case_seed(cfg,entry,schedule)
                    rng=random.Random(seed_case)
                    case=sample_case(entry,rng,maximum,cfg['protocol'],schedule)
                    p=case['program'];x=list(case['initial']);history=context_text(p,x)
                    core.meter.counts.clear();sync(device);started=time.perf_counter()
                    if method=='symbolic':state=None;pred=evaluate(p,x)
                    elif method=='fresh_direct':
                        state=context_text(p,x);pred=read_all(core,state,p.n,rng,'history')
                    elif method=='history_no_cache':
                        state=None;pred=read_all(core,history,p.n,rng,'history')
                    elif method=='cached_context':
                        state=core.start_context_cache(history)
                        pred=read_all(core,state,p.n,rng,'cache')
                    else:state=core.encode([p],[x]);pred=read_all(core,state,p.n,rng)
                    sync(device);encode_and_initial_query_seconds=time.perf_counter()-started
                    prediction_trace=[''.join(map(str,pred))]
                    teacher_trace=[];teacher_seconds=0.;teacher_meter=Counter()
                    checking=time.perf_counter();metric=TrajectoryMetrics(evaluate(p,x),pred)
                    verification_seconds=time.perf_counter()-checking;update_seconds=0.;query_seconds=0.
                    peak_state=current_memory_bytes(method,state,p,x,history)
                    for t,e in enumerate(case['edits'],1):
                        # The program and private oracle stay in this evaluator, not in U.
                        previous_x=list(x);x=apply_edit(x,e['index'],e['new'])
                        instruction=edit_text(e['index'],e['new'],e.get('old_public'))
                        sync(device);started=time.perf_counter()
                        if method in METHODS:state=apply_updater(updater,state,[e],core.meter)
                        elif method=='fresh_reencode':state=core.encode([p],[x])
                        elif method=='fresh_direct':state=context_text(p,x)
                        elif method=='history_no_cache':history+='\n'+instruction
                        elif method=='cached_context':state=core.append_context_cache(state,instruction)
                        sync(device);update_seconds+=time.perf_counter()-started
                        started=time.perf_counter()
                        if method=='symbolic':pred=evaluate(p,x)
                        elif method=='fresh_direct':pred=read_all(core,state,p.n,rng,'history')
                        elif method=='history_no_cache':
                            pred=read_all(core,history,p.n,rng,'history')
                        elif method=='cached_context':pred=read_all(core,state,p.n,rng,'cache')
                        else:pred=read_all(core,state,p.n,rng)
                        sync(device);query_seconds+=time.perf_counter()-started
                        prediction_trace.append(''.join(map(str,pred)))
                        checking=time.perf_counter();metric.step(evaluate(p,x),pred,p.reachable(e['index']))
                        verification_seconds+=time.perf_counter()-checking
                        teacher_scores=None
                        if method in METHODS and number<cfg['evaluation'].get('teacher_forced_programs',0):
                            before_meter=core.meter.counts.copy();sync(device);extra_started=time.perf_counter()
                            teacher_z=core.encode([p],[previous_x]);teacher_z=apply_updater(updater,teacher_z,[e],core.meter)
                            teacher_pred=read_all(core,teacher_z,p.n,random.Random(seed_case+90000+t))
                            sync(device);teacher_seconds+=time.perf_counter()-extra_started
                            teacher_meter.update(core.meter.counts-before_meter)
                            teacher_trace.append(''.join(map(str,teacher_pred)))
                            teacher_scores=one_step_scores(evaluate(p,previous_x),evaluate(p,x),teacher_pred)
                        peak_state=max(peak_state,current_memory_bytes(method,state,p,x,history))
                        if t in horizons:
                            records.append({'program_id':entry['id'],'cell':cell,'family':p.family,'nodes':p.n,'schedule':schedule,
                                            'horizon':t,'seed':seed,'method':method,'teacher_forced_diagnostic':teacher_scores,**metric.snapshot()})
                        ensure_running(root,'evaluation')
                    costs.append({'program_id':entry['id'],'cell':cell,'schedule':schedule,
                         'encode_and_initial_query_seconds':encode_and_initial_query_seconds,'update_seconds':update_seconds,
                         'query_seconds':query_seconds,'verification_seconds':verification_seconds,
                         'teacher_forcing_diagnostic_seconds':teacher_seconds,
                         'model_inference_seconds':encode_and_initial_query_seconds+update_seconds+query_seconds,
                         'total_audited_seconds':encode_and_initial_query_seconds+update_seconds+query_seconds+verification_seconds+teacher_seconds,
                         'peak_persistent_state_tensor_and_explicit_text_bytes':peak_state,
                         'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None,
                         'all_node_queries':p.n*(maximum+1),'updates':maximum,
                         'meter':dict(core.meter.counts-teacher_meter),'teacher_forcing_meter':dict(teacher_meter)})
                    atomic_json(shard_path,{'identity':ident,'program_id':entry['id'],'cell':cell,'schedule':schedule,'seed_case':seed_case,
                        'initial_inputs':case['initial'],'public_edits':[{k:v for k,v in e.items() if k!='old_private'} for e in case['edits']],
                        'prediction_trace':prediction_trace,'teacher_forced_prediction_trace':teacher_trace,
                        'records':records[record_start:],'cost':costs[-1]})
                if updater is not None and cfg['evaluation']['laws'] and number<cfg['evaluation']['law_programs']:
                    law_path=shard_dir/f'{cell}_{entry["id"]}_laws.json'
                    if law_path.exists():
                        saved_law=json.loads(law_path.read_text());validate_laws(saved_law,entry,cfg,cell,ident);laws.append(saved_law)
                    else:
                        p=Program.from_dict(entry['program'])
                        law_rng=random.Random(int(digest([cfg['data_seed'],entry['id'],'laws'])[:12],16))
                        law_initial=[law_rng.randrange(2) for _ in range(p.roots)]
                        before=core.meter.counts.copy();sync(device);started=time.perf_counter()
                        law_values=eval_laws(core,updater,p,law_initial,cfg,law_rng)
                        sync(device)
                        record={'identity':ident,'program_id':entry['id'],'cell':cell,'initial_inputs':law_initial,'results':law_values,
                                'seconds':time.perf_counter()-started,'meter':dict(core.meter.counts-before),
                                'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None}
                        laws.append(record);atomic_json(law_path,record)
                ensure_running(root,'evaluation')
    peak=max([c['cuda_peak_allocated_bytes'] for c in costs]+[v['cuda_peak_allocated_bytes'] for v in laws]) if device.type=='cuda' else None
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform!='darwin':rss*=1024
    resources={'query_policy':{'batch_limit':cfg['model']['query_batch'],'all_nodes':True,'order':'same seeded permutation after update','cache_query_policy':'clone per batch'},
       'cuda_peak_allocated_bytes':peak,'process_rss_highwater_bytes':rss,
       'auxiliary_law_evaluation_seconds':sum(row['seconds'] for row in laws),
       'shared_model_parameter_bytes':sum(p.numel()*p.element_size() for p in core.parameters()),
       'shared_model_buffer_bytes':sum(p.numel()*p.element_size() for p in core.buffers()),
       'updater_parameter_bytes':sum(p.numel()*p.element_size() for p in updater.parameters()) if updater is not None else 0,
       'capacity_matched':method in METHODS or method=='copy','symbolic_oracle':method=='symbolic'}
    require({str(p.relative_to(root)) for p in shard_dir.glob('*.json')}==set(plan),'Raw prediction/law coverage mismatch')
    case_hashes={relative:sha(root/relative) for relative in sorted(plan)}
    measured={'identity':ident,'resources':resources,'raw_case_hashes':case_hashes}
    atomic_json(measurement_path,measured)
    raw_shards={**case_hashes,str(measurement_path.relative_to(root)):sha(measurement_path)}
    result=evaluation_summary(cfg,ident,records,costs,laws,raw_shards,resources)
    result=json.loads(json.dumps(result,allow_nan=False))
    validate_evaluation(root,cfg,data,seed,method,result,True)
    publish_evaluation_summary(root,dest,result)


def validate_cfg(cfg):
    def positive_int(value,label,minimum=1):
        require(type(value) is int and value>=minimum, 'Invalid integer setting: '+label)
    require(cfg['model']['backend'] in ('tiny','hf'),'Unknown model backend')
    require(cfg['protocol'] in ('new_only','old_new','flip_only'),'Unknown information protocol')
    require(type(cfg['data_seed']) is int,'Invalid integer setting: data_seed')
    for key in ('horizon','encoder_steps','update_steps','encoder_batch','update_batch','queries',
                'validate_every','validation_batches','log_every'):
        positive_int(cfg['train'][key], 'train.'+key)
    positive_int(cfg.get('cpu_threads',1),'cpu_threads')
    positive_int(cfg['data']['roots'],'data.roots',2)
    for key in ('train_programs','validation_programs','test_programs','examples_per_program'):
        positive_int(cfg['data'][key],'data.'+key)
    for key in ('train_sizes','test_sizes'):
        require(isinstance(cfg['data'][key],list) and bool(cfg['data'][key]),'Empty program sizes: '+key)
        for size in cfg['data'][key]:positive_int(size,'data.'+key)
    require(set(cfg['data']['train_sizes']).isdisjoint(cfg['data']['test_sizes']),
            'Size extrapolation requires disjoint train_sizes and test_sizes')
    for key in ('max_nodes','max_length','state_dim','rule_slots','value_slots','query_batch','update_heads','update_layers'):
        positive_int(cfg['model'][key],'model.'+key)
    require(cfg['model']['state_dim']%cfg['model']['update_heads']==0,'Updater dimension must be divisible by attention heads')
    if cfg['model']['backend']=='tiny':
        for key in ('tiny_dim','tiny_layers','tiny_heads'):positive_int(cfg['model'][key],'model.'+key)
        require(cfg['model']['tiny_dim']%2==0 and cfg['model']['tiny_dim']%cfg['model']['tiny_heads']==0,'Invalid tiny backbone dimensions')
    require(all(type(seed) is int and 0<=seed<2**32 for seed in cfg['seeds']),'Invalid random seed')
    require(bool(cfg['seeds']) and len(set(cfg['seeds']))==len(cfg['seeds']),'Seeds must be nonempty and unique')
    require(len(set(cfg['methods']))==len(cfg['methods']) and set(cfg['methods'])<=set(METHODS),'Invalid/duplicate methods')
    require(len(set(cfg['baselines']))==len(cfg['baselines']) and set(cfg['baselines'])<={'copy','fresh_reencode','fresh_direct','history_no_cache','cached_context','symbolic'},'Invalid/duplicate baselines')
    require(all(n>=cfg['data']['roots']+4 for n in cfg['data']['train_sizes']+cfg['data']['test_sizes']),'Program too small')
    require(max(cfg['data']['test_sizes']+cfg['data']['train_sizes'])<=cfg['model']['max_nodes'],'Program exceeds variable limit')
    require(cfg['model']['query_batch']>0,'Query batch must be positive')
    layout=cfg['model'].get('state_layout','latent_slots')
    require(layout in ('latent_slots','node_predictions'),'Unknown state layout')
    if layout=='node_predictions':
        require(cfg['model']['rule_slots']==cfg['model']['value_slots']==cfg['model']['max_nodes'] and cfg['model']['state_dim']>=3,'Invalid node-state dimensions')
    require(type(cfg['model'].get('encode_query_batch',cfg['model']['query_batch'])) is int and cfg['model'].get('encode_query_batch',cfg['model']['query_batch'])>0,'Invalid encoder query batch')
    require(cfg['train'].get('encoder_query_policy','sampled') in ('sampled','all_nodes'),'Unknown encoder query policy')
    require(cfg['train'].get('encoder_selection','composite') in ('composite','state_task'),'Unknown encoder selection objective')
    for name in ('encoder_lr','update_lr','encoder_backbone_lr'):
        if name in cfg['train']:require(np.isfinite(cfg['train'][name]) and cfg['train'][name]>0,'Invalid learning rate: '+name)
    for name in ('weight_decay','alignment_weight','rule_weight','direct_weight'):
        require(np.isfinite(cfg['train'][name]) and cfg['train'][name]>=0,'Invalid objective coefficient: '+name)
    initializer=cfg['train'].get('encoder_initialization')
    if initializer is not None:
        require(cfg['evidence_class']!='pretrained_confirmatory_protocol','Parameter transfer requires an explicitly declared development protocol')
        require(set(initializer)=={'checkpoint','sha256','source_run'},'Invalid encoder initialization specification')
        require(isinstance(initializer['sha256'],str) and len(initializer['sha256'])==64 and all(c in '0123456789abcdef' for c in initializer['sha256']),'Invalid initializer SHA256')
    horizons=cfg['evaluation']['horizons']
    require(horizons and all(type(h) is int and h>0 for h in horizons) and horizons==sorted(set(horizons)),'Invalid evaluation horizons')
    require(bool(cfg['evaluation']['schedules']) and len(set(cfg['evaluation']['schedules']))==len(cfg['evaluation']['schedules']),'Invalid schedules')
    require(set(cfg['evaluation']['schedules'])<={'random','no_op','repeat','overwrite','restore'},'Unknown evaluation schedule')
    require(type(cfg['evaluation']['laws']) is bool,'Invalid law evaluation flag')
    for key in ('law_programs','teacher_forced_programs'):
        positive_int(cfg['evaluation'].get(key,0),'evaluation.'+key,0)
    if cfg['model']['backend']=='tiny':require('cached_context' not in cfg['baselines'],'Tiny backend has no KV cache')
    gate=cfg.get('quality_gate',{})
    if cfg['evidence_class']=='pretrained_confirmatory_protocol':
        require(cfg['model']['backend']=='hf' and not cfg['model'].get('hf_random_contract_test'),
                'Confirmatory protocol requires pretrained weights')
        require(gate.get('enabled') is True,'Confirmatory protocol requires a frozen ID quality gate')
    if gate.get('enabled',False):
        require(type(gate.get('programs')) is int and 0<gate['programs']<=cfg['data']['validation_programs'],'Invalid quality program count')
        require(type(gate.get('replicates')) is int and gate['replicates']>0,'Invalid quality replicate count')
        for key in ('accuracy_min','exact_case_min','majority_gain_min'):
            require(isinstance(gate.get(key),(int,float)) and 0<=gate[key]<=1,f'Invalid quality threshold: {key}')


def check_preflight_history(core, cfg, data, root):
    """Check the token budget of each enabled text baseline on its frozen cases."""
    baselines=set(cfg['baselines'])
    direct='fresh_direct' in baselines
    history='history_no_cache' in baselines
    cached='cached_context' in baselines
    if not (direct or history or cached):
        return 0
    # DSLTokenizer splits on whitespace. Its streaming path keeps one BOS and
    # one EOS, so its summed length also equals full-text tokenization exactly.
    dsl_history=history and isinstance(core.backbone.tokenizer,DSLTokenizer)
    full_history=history and not dsl_history
    streamed=cached or dsl_history
    horizon=max(cfg['evaluation']['horizons'])
    limit=cfg['model']['max_length']
    longest=0
    batch=cfg['model']['query_batch']
    schedules=evaluation_schedules(cfg)

    def query_batches(nodes):
        for start in range(0,nodes,batch):
            yield [f'\nQUERY v{node}' for node in range(start,min(start+batch,nodes))]

    @cache
    def edit_width(edit):
        return core.stream_tokenize([edit])[0].shape[1]

    @cache
    def streamed_query_width(nodes):
        return max(core.stream_tokenize(rows,final=True)[0].shape[1] for rows in query_batches(nodes))

    def full_width(text,nodes):
        return max(core.tokenize([text+query for query in rows])[0].shape[1] for rows in query_batches(nodes))

    def check(width,method,cell,program_id,schedule):
        nonlocal longest
        require(width<=limit,f'Preflight {method} {cell}/{program_id} ({schedule}) needs {width} tokens, '
                f'exceeding max_length={limit}; truncation is not allowed')
        longest=max(longest,width)

    for cell in CELLS:
        for entry in data['splits'][cell]:
            checked_assignments=set()
            for schedule in schedules:
                ensure_running(root,'preflight_context_lengths')
                seed=evaluation_case_seed(cfg,entry,schedule)
                case=sample_case(entry,random.Random(seed),horizon,cfg['protocol'],schedule)
                program=case['program']
                inputs=case['initial']
                context=context_text(program,inputs)
                edits=['\n'+edit_text(edit['index'],edit['new'],edit.get('old_public')) for edit in case['edits']]
                if streamed:
                    # Appends only increase the prefix length. Query clones use
                    # the longest suffix in any of the actual query batches.
                    prefix=core.stream_tokenize([context],initial=True)[0].shape[1]
                    width=prefix+sum(edit_width(edit) for edit in edits)+streamed_query_width(program.n)
                    check(width,'cached_context' if cached else 'history_no_cache',cell,entry['id'],schedule)
                if full_history:
                    check(full_width(context,program.n),'history_no_cache',cell,entry['id'],schedule)
                    for edit in edits:
                        context+=edit
                        check(full_width(context,program.n),'history_no_cache',cell,entry['id'],schedule)
                if direct:
                    assignments=[inputs]
                    for edit in case['edits']:
                        inputs=apply_edit(inputs,edit['index'],edit['new'])
                        assignments.append(inputs)
                    for assignment in assignments:
                        key=tuple(assignment)
                        if key not in checked_assignments:
                            checked_assignments.add(key)
                            width=full_width(context_text(program,assignment),program.n)
                            check(width,'fresh_direct',cell,entry['id'],schedule)
    return longest


def preflight(cfg,data,root,device,allow_download):
    ensure_running(root,'preflight_entry')
    path=root/'preflight.json'
    if path.exists():return
    core=make_core(cfg,cfg['seeds'][0],device,allow_download)
    ensure_running(root,'preflight_model_loaded')
    train_entry=max(data['splits']['train'],key=lambda e:Program.from_dict(e['program']).n)
    test_entry=max(data['splits']['joint'],key=lambda e:Program.from_dict(e['program']).n)
    p=Program.from_dict(test_entry['program']);x=[0]*p.roots
    longest_history=check_preflight_history(core,cfg,data,root)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    core.train();loss,_=stage1_batch(core,[train_entry],cfg,random.Random(319));loss.backward();core.zero_grad(set_to_none=True)
    ensure_running(root,'preflight_encoder_backward')
    core.freeze();update=StateUpdater(cfg['model'],core.meter).to(device)
    with torch.no_grad():state=core.encode([p],[x])
    state=apply_updater(update,state,[{'index':0,'new':1}],core.meter)
    testloss=core.read(state,torch.tensor([[p.n-1]],device=device)).square().mean();testloss.backward()
    require(sum(float(v.grad.abs().sum()) for v in update.parameters() if v.grad is not None)>0, 'Frozen reader input gradient is zero')
    cached=False
    if 'cached_context' in cfg['baselines']:
        schedule=evaluation_schedules(cfg)[0]
        case=sample_case(test_entry,random.Random(evaluation_case_seed(cfg,test_entry,schedule)),1,cfg['protocol'],schedule)
        edit=case['edits'][0]
        with torch.no_grad():
            cache=core.start_context_cache(context_text(p,case['initial']))
            cache=core.append_context_cache(cache,edit_text(edit['index'],edit['new'],edit.get('old_public')))
            core.query_context_cache(cache,0)
        cached=True
    atomic_json(path,{'status':'runtime_contract_passed_not_a_performance_result','backend':cfg['model']['backend'],
          'pretrained_weights_loaded':cfg['model']['backend']=='hf' and not cfg['model'].get('hf_random_contract_test',False),
          'longest_checked_history_tokens':longest_history,'encoder_backward':True,'frozen_reader_input_gradient':True,
          'kv_cache_contract':cached,
          'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    ap.add_argument('--stage',default='all',choices=('all','prepare','preflight','encoder','quality','updater','evaluate'))
    ap.add_argument('--seed',type=int);ap.add_argument('--method',choices=list(METHODS)+['copy','fresh_reencode','fresh_direct','history_no_cache','cached_context','symbolic'])
    ap.add_argument('--resume',action='store_true');ap.add_argument('--allow-download',action='store_true')
    args=ap.parse_args();cfg=json.loads(args.config.read_text());validate_cfg(cfg)
    try:
        return execute(args,cfg)
    except CheckpointedStop as exc:
        publish_pause(args.output,exc)
        return PAUSE_EXIT_CODE


def execute(args,cfg):
    ensure_running(args.output,'entry')
    root=args.output;manifest_path=root/'manifest.json'
    if args.seed is not None:require(args.seed in cfg['seeds'],'Seed not declared')
    updater_methods=cfg['methods']
    if args.method is not None:
        require(args.method in cfg['methods']+cfg['baselines'],'Method not declared')
        if args.stage=='updater':require(args.method in METHODS,'Requested method has no trainable updater')
        updater_methods=[args.method] if args.method in METHODS else []
    torch.set_num_threads(cfg.get('cpu_threads',1));device=choose_device(args.device)
    allowed={'pause_receipt.json','.prepare.lock'}
    if not manifest_path.exists() and root.exists() and any(p.name not in allowed for p in root.iterdir()):
        raise FileExistsError('New run output must be empty; incomplete preparation must be inspected or restored')
    root.mkdir(parents=True,exist_ok=True)
    # Creation is exclusive; initialized runs admit parallel read-only checks.
    with seed_lock(root/'.prepare.lock',shared=manifest_path.exists()):
        if manifest_path.exists():
            if not args.resume:raise FileExistsError('Run exists; use --resume with unchanged code/config, or choose a new run directory')
            manifest,stored_cfg,data,_=read_frozen_run(root)
            require(manifest.get('schema_version')==SCHEMA, 'Older run requires explicit migration')
            if stored_cfg!=cfg or manifest['source_sha256']!=source_manifest():raise ValueError('Refusing to mix changed code/config with an existing run')
            if manifest['device']!=str(device):raise ValueError('Refusing to resume with a different device type')
            current_versions=versions()
            for name in ('torch','numpy','transformers','peft','huggingface-hub'):
                if manifest['versions'].get(name)!=current_versions.get(name):raise ValueError(f'Resume dependency mismatch: {name}')
            if device.type=='cuda' and manifest.get('hardware',{}).get('gpu_name')!=torch.cuda.get_device_name(device):
                raise ValueError('Refusing to resume on a different GPU model')
        else:
            if any(p.name not in allowed for p in root.iterdir()):raise FileExistsError('New run output must be empty')
            manifest={'schema_version':SCHEMA,'created_unix':time.time(),'config':cfg,'source_sha256':source_manifest(),'versions':versions(),
                      'evidence_class':cfg['evidence_class'],
                      'pretrained_backend':cfg['model']['backend']=='hf' and not cfg['model'].get('hf_random_contract_test',False),
                      'device':str(device),'hardware':{'machine':platform.machine(),'cpu_threads':torch.get_num_threads(),
                          'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                          'cuda_version':torch.version.cuda,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()},
                      'notes':'Completed JSON results are immutable; last/best training checkpoints and append-only logs support resume.'}
            atomic_json(root/'config.json',cfg)
            with atomic_binary(root/'source_snapshot.zip',replace=False) as stream:
                with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
                    source_root=Path(__file__).resolve().parent
                    for relative,expected in manifest['source_sha256'].items():
                        content=(source_root/relative).read_bytes()
                        if hashlib.sha256(content).hexdigest()!=expected:raise RuntimeError('Source changed while snapshotting')
                        archive.writestr('experiments/'+relative,content)
            data=build_data(cfg,root/'data.json')
            # Republish through the durable writer before committing the manifest.
            atomic_json(root/'data.json',data,replace=True)
            atomic_json(root/'data_integrity.json',{'file_sha256':sha(root/'data.json'),'payload_sha256':data['sha256']})
            atomic_json(manifest_path,manifest)
            read_frozen_run(root)
    ensure_running(root,'prepared')
    if args.stage=='prepare':return
    if args.stage in ('all','preflight'):
        try:
            # Different seed workers share one preflight artifact. Wait for its
            # owner, then let preflight reuse the completed check.
            with seed_lock(root/'.preflight.lock',blocking=True):
                preflight(cfg,data,root,device,args.allow_download)
        except CheckpointedStop:raise
        except BaseException as exc:
            append_event(root/'failures.jsonl',{'time_unix':time.time(),'stage':'preflight','exception':repr(exc),'traceback':traceback.format_exc()})
            raise
    if args.stage=='preflight':return
    seeds=[args.seed] if args.seed is not None else cfg['seeds']
    try:
        for seed in seeds:
            with seed_lock(root/f'seed_{seed}.lock'):
                if seed not in cfg['seeds']:raise ValueError('Seed not declared in configuration')
                encoder_path=root/f'seed_{seed}'/'encoder'/'best.pt'
                if args.stage in ('all','encoder'):encoder_path=train_encoder(cfg,data,root,seed,device,args.allow_download)
                if args.stage in ('all','quality'):
                    from .quality import run_quality
                    run_quality(root,cfg,data,seed,device,args.allow_download)
                if args.stage in ('all','updater'):
                    for method in updater_methods:
                        if method not in METHODS:raise ValueError('Requested method has no trainable updater')
                        train_updater(cfg,data,root,seed,method,device,encoder_path,args.allow_download)
                if args.stage in ('all','evaluate'):
                    for method in ([args.method] if args.method else cfg['methods']+cfg['baselines']):
                        evaluate_method(cfg,data,root,seed,method,device,encoder_path,args.allow_download)
    except CheckpointedStop:raise
    except BaseException as exc:
        append_event(root/'failures.jsonl',{'time_unix':time.time(),'stage':args.stage,'seed':args.seed,'method':args.method,
                    'exception':repr(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__':raise SystemExit(main())
