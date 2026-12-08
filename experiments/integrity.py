"""Strict checkpoint loading and evidence validation, shared by resume and audit."""
from pathlib import Path
import math
from pickle import UnpicklingError
import random
import hashlib
import json
import numpy as np

import torch
from .checks import require
from .data import Program, digest, sample_case, evaluate, apply_edit
from .io import read_checked_json, sha, source_manifest
from .metrics import TrajectoryMetrics, law_result, one_step_scores

SCHEMA = 3
CELLS = ('id', 'structure', 'size', 'joint')


def identity(cfg, data_sha, seed, stage, method=None, encoder_sha=None, updater_sha=None, source_sha=None,schema_version=SCHEMA):
    return {'schema_version': schema_version, 'config_sha256': digest(cfg),
            'source_sha256': source_sha or digest(source_manifest()), 'data_sha256': data_sha,
            'seed': seed, 'stage': stage, 'method': method,
            'encoder_sha256': encoder_sha, 'updater_sha256': updater_sha}


def model_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        require(isinstance(value, torch.Tensor), f'Non-tensor model entry: {name}')
        tensor = value.detach().cpu().contiguous()
        result.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        result.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def record_digest(record):
    """Canonical digest of the whole capsule, including optimizer and RNG state."""
    h=hashlib.sha256()
    def visit(value):
        if isinstance(value,torch.Tensor):
            t=value.detach().cpu().contiguous();h.update(b'T');visit(str(t.dtype));visit(tuple(t.shape));h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value,np.ndarray):
            h.update(b'N');visit(str(value.dtype));visit(tuple(value.shape));h.update(value.tobytes())
        elif isinstance(value,dict):
            h.update(b'D');visit(len(value))
            for key in sorted(value,key=lambda k:(type(k).__name__,str(k))):visit(key);visit(value[key])
        elif isinstance(value,(list,tuple)):
            h.update(b'L' if isinstance(value,list) else b'Q');visit(len(value))
            for item in value:visit(item)
        elif value is None:h.update(b'Z')
        elif type(value) is bool:h.update(b'B1' if value else b'B0')
        elif isinstance(value,(int,np.integer)):h.update(b'I'+str(int(value)).encode()+b';')
        elif isinstance(value,(float,np.floating)):h.update(b'F'+float(value).hex().encode()+b';')
        elif isinstance(value,str):
            raw=value.encode();h.update(b'S'+str(len(raw)).encode()+b':'+raw)
        else:raise ValueError(f'Unsupported checkpoint value: {type(value).__name__}')
    visit({k:v for k,v in record.items() if k!='record_sha256'});return h.hexdigest()


def model_layout(model):
    def specs(values):
        return {n:{'shape':list(t.shape),'dtype':str(t.dtype),'bytes':t.numel()*t.element_size()}
                for n,t in values}
    return {'parameters':specs(model.named_parameters()),'buffers':specs(model.named_buffers())}


def validate_resume(record,max_steps=None,optimizer=None):
    import random
    required={'model','optimizer','rng','sampling_rng','step','best','elapsed_seconds','meter'}
    require(required<=set(record),'Incomplete resume capsule')
    step=record['step'];require(type(step) is int and step>0 and (max_steps is None or step<=max_steps),'Resume progress outside training budget')
    require(math.isfinite(record['elapsed_seconds']) and record['elapsed_seconds']>=0,'Invalid elapsed training time')
    require(not math.isnan(record['best']),'Invalid best validation value')
    random.Random(0).setstate(record['sampling_rng']);random.Random(0).setstate(record['rng']['python'])
    np.random.RandomState(0).set_state(record['rng']['numpy'])
    rng=record['rng']['torch'];require(isinstance(rng,torch.Tensor) and rng.dtype==torch.uint8 and rng.shape==torch.get_rng_state().shape,'Invalid CPU RNG state')
    for rng in record['rng']['cuda']:require(isinstance(rng,torch.Tensor) and rng.dtype==torch.uint8 and rng.ndim==1 and rng.numel()>0,'Invalid CUDA RNG state')
    if 'cuda_device' in record['rng']:
        index=record['rng']['cuda_device']
        require(type(index) is int and index>=0 and len(record['rng']['cuda'])==1,'Invalid scoped CUDA RNG state')
    require(all(type(v) is int and v>=0 for v in record['meter'].values()),'Invalid training meter')
    opt=record['optimizer'];groups=opt.get('param_groups',[]);ids=[i for g in groups for i in g['params']]
    require(ids and len(ids)==len(set(ids)) and set(opt.get('state',{}))==set(ids),'Missing/duplicate optimizer states')
    if optimizer is not None:
        expected=optimizer.state_dict()['param_groups'];require(groups==expected,'Optimizer configuration/parameter order mismatch')
        params=[p for g in optimizer.param_groups for p in g['params']]
    else:params=None
    for index,key in enumerate(ids):
        state=opt['state'][key];counter=state.get('step')
        count=counter.item() if isinstance(counter,torch.Tensor) and counter.numel()==1 else counter
        require(count==step,'Optimizer step count differs from declared progress')
        require({'exp_avg','exp_avg_sq'}<=set(state),'Incomplete Adam moments')
        for name in ('exp_avg','exp_avg_sq'):
            value=state[name];require(isinstance(value,torch.Tensor) and bool(torch.isfinite(value).all()),'Nonfinite optimizer state')
            if params is not None:require(value.shape==params[index].shape and value.dtype==params[index].dtype,'Optimizer tensor shape/dtype mismatch')
        require(bool((state['exp_avg_sq']>=0).all()),'Negative Adam variance')


def checkpoint_record(record, expected_identity,allow_legacy=False,resume=False,max_steps=None,optimizer=None):
    require(record.get('identity') == expected_identity, 'Checkpoint identity mismatch')
    require(record.get('model_sha256') == model_digest(record['model']), 'Checkpoint model checksum mismatch')
    if expected_identity['schema_version']>=3:
        require(record.get('record_sha256')==record_digest(record),'Checkpoint resume/metadata checksum mismatch')
        require(record.get('kind')==('resume' if resume else 'selected'),'Wrong checkpoint kind')
        require(isinstance(record.get('model_layout'),dict),'Missing model layout')
    else:require(allow_legacy,'Older checkpoint requires explicit migration')
    if resume:validate_resume(record,max_steps,optimizer)
    else:
        require(type(record.get('step')) is int and record['step']>0 and (max_steps is None or record['step']<=max_steps),'Invalid selected checkpoint step')
        require(math.isfinite(record['validation_loss']),'Invalid checkpoint validation loss')
    return record


def load_parameters(model, state, trainable_only=False):
    expected = ({name for name, p in model.named_parameters() if p.requires_grad}
                if trainable_only else set(model.state_dict()))
    require(set(state) == expected,
            f'Checkpoint parameter set mismatch: missing={sorted(expected-set(state))}, extra={sorted(set(state)-expected)}')
    reference = model.state_dict()
    for name, tensor in state.items():
        require(isinstance(tensor, torch.Tensor), f'Not a tensor: {name}')
        require(tensor.shape == reference[name].shape and tensor.dtype == reference[name].dtype,
                f'Checkpoint shape/dtype mismatch: {name}')
        require(not tensor.is_floating_point() or bool(torch.isfinite(tensor).all()), f'Nonfinite parameter: {name}')
    loaded = model.load_state_dict(state, strict=False)
    require(not loaded.unexpected_keys and set(loaded.missing_keys) == set(reference)-expected,
            'Unexpected model loading result')


def read_checkpoint(path, expected_identity, model=None, trainable_only=False,allow_legacy=False,resume=False,max_steps=None,optimizer=None):
    record = checkpoint_record(torch.load(path, map_location='cpu', weights_only=False), expected_identity,allow_legacy,resume,max_steps,optimizer)
    if model is not None:
        if expected_identity['schema_version']>=3:require(record['model_layout']==model_layout(model),'Checkpoint model layout mismatch')
        load_parameters(model, record['model'], trainable_only)
    return record


def selection_binding(selected):
    return {'step': selected['step'], 'model_sha256': selected['model_sha256']}


def validate_selected_pair(selected, resume, validate_every, max_steps):
    """Validate the same training selection for both resume and read-only audit."""
    step=selected['step']
    require(type(step) is int and 0<step<=resume['step'] and (step%validate_every==0 or step==max_steps),
            'Selected checkpoint is outside the validated steps')
    require(math.isfinite(selected['validation_loss']) and selected['validation_loss']==resume['best'],
            'Selected checkpoint score differs from resume state')
    require(selected.get('model_layout')==resume.get('model_layout') and set(selected['model'])==set(resume['model']),
            'Selected checkpoint parameter layout differs from resume state')
    for name,value in selected['model'].items():
        reference=resume['model'][name]
        require(isinstance(value,torch.Tensor) and isinstance(reference,torch.Tensor)
                and value.shape==reference.shape and value.dtype==reference.dtype,
                'Invalid selected checkpoint parameter: '+name)
        if value.is_floating_point() or value.is_complex():
            require(bool(torch.isfinite(value).all()),'Nonfinite checkpoint parameter in selected model: '+name)
            require(bool(torch.isfinite(reference).all()),'Nonfinite checkpoint parameter in resume model: '+name)
    binding=resume.get('selected_checkpoint')
    if binding is not None:
        if selected.get('identity') is None:
            # Legacy payloads may preserve a resume binding without a selected-checkpoint header.
            observed={'step':step,'model_sha256':model_digest(selected['model'])}
        else:
            observed=selection_binding(selected)
        require(observed==binding,'Selected checkpoint differs from committed resume selection')


def validate_selected_resume(path, resume, expected_identity, validate_every, max_steps, *, allow_pending=False):
    """Prefer a valid committed selection. A pending file is only a recovery option."""
    path=Path(path)
    binding=resume.get('selected_checkpoint')
    if resume['step']<min(validate_every,max_steps):
        require(resume['best']==float('inf') and binding is None and not path.exists(),
                'Unexpected selected checkpoint before first validation')
        return

    def checked(candidate):
        require(candidate.is_file(),'Missing selected checkpoint for resume')
        selected=read_checkpoint(candidate,expected_identity,max_steps=resume['step'])
        validate_selected_pair(selected,resume,validate_every,max_steps)
        return candidate

    try:
        return checked(path)
    except (OSError, ValueError, RuntimeError, EOFError, UnpicklingError):
        pending=path.with_name('best.pending.pt')
        if not (allow_pending and binding is not None and pending.is_file()):
            raise
        return checked(pending)


def teacher_cache_identity(cfg, data, seed, encoder_sha, source_sha):
    return {'encoder_sha256':encoder_sha,'data_sha256':data['sha256'],'seed':seed,
            'protocol':cfg['protocol'],'horizon':cfg['train']['horizon'],
            'examples_per_program':cfg['data']['examples_per_program'],
            'config_sha256':digest(cfg),'source_sha256':source_sha}


def validate_initialization(root, cfg, data, seed):
    """A resumed or imported transfer run must retain its original provenance."""
    spec = cfg['train'].get('encoder_initialization')
    if spec is None:return None
    path = Path(root)/f'seed_{seed}/encoder/initialization.json'
    require(path.is_file(), 'Missing encoder initialization receipt')
    record = json.loads(path.read_text())
    require(record.get('policy') == spec and record.get('optimizer_steps_imported') == 0 and
            record.get('rng_imported') is False, 'Invalid encoder initialization provenance')
    for split,key in (('train','training_template_sha256'),('validation','validation_template_sha256')):
        require(record.get(key) == digest(data['splits'][split]), 'Encoder initialization template mismatch')
    return record


def completion(root, cfg, data, seed, method=None, required=True):
    directory = Path(root)/f'seed_{seed}'/(method or 'encoder')
    path = directory/'complete.json'
    if not path.exists():
        require(not required, f'Missing completion record: {path}')
        return None
    done = json.loads(path.read_text())
    require(done.get('status') == 'complete' and done.get('seed') == seed, f'Wrong completion identity: {path}')
    require(done.get('best_checkpoint_sha256') == sha(directory/'best.pt'), f'Completed checkpoint checksum mismatch: {path}')
    if method is None:
        require(done.get('steps') == cfg['train']['encoder_steps'], 'Encoder training budget mismatch')
        if cfg['train'].get('encoder_initialization') is not None:
            initializer=directory/'initialization.json'
            require(initializer.is_file() and done.get('initialization_sha256')==sha(initializer),'Encoder initialization receipt mismatch')
            validate_initialization(root,cfg,data,seed)
    else:
        require(done.get('method') == method, 'Updater completion method mismatch')
        require(done.get('encoder_sha256') == sha(Path(root)/f'seed_{seed}/encoder/best.pt'), 'Updater encoder mismatch')
        transitions = cfg['train']['update_steps']*cfg['train']['update_batch']*cfg['train']['horizon']
        require(done.get('training_transitions') == transitions, 'Updater training budget mismatch')
        require(done.get('query_supervision_events') == transitions*cfg['train']['queries'], 'Query supervision budget mismatch')
        require(done['teacher_identity']['data_sha256'] == data['sha256'], 'Teacher data mismatch')
        require(done['teacher_identity']['encoder_sha256'] == done['encoder_sha256'], 'Teacher encoder mismatch')
    manifest_path=Path(root)/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get('schema_version',1)>=2: require(done.get('identity') is not None, 'Missing completion identity')
    if done.get('identity') is not None:
        expected = identity(cfg, data['sha256'], seed, 'updater' if method else 'encoder', method,
                            sha(Path(root)/f'seed_{seed}/encoder/best.pt') if method else None,
                            source_sha=digest(manifest['source_sha256']) if manifest else None,
                            schema_version=manifest.get('schema_version',SCHEMA))
        require(done['identity'] == expected, 'Completion identity mismatch')
        if method is not None:
            require(done['teacher_identity']==teacher_cache_identity(cfg,data,seed,done['encoder_sha256'],expected['source_sha256']),
                    'Teacher-cache protocol/seed/source mismatch')
        limit=cfg['train']['update_steps' if method else 'encoder_steps']
        selected=read_checkpoint(directory/'best.pt', expected,allow_legacy=True,max_steps=limit)
        require((directory/'last.pt').is_file(),'Missing final resume checkpoint')
        if expected['schema_version']>=3:
            require(done.get('last_checkpoint_sha256')==sha(directory/'last.pt'),'Final resume checkpoint checksum mismatch')
        last=read_checkpoint(directory/'last.pt',expected,allow_legacy=True,resume=True,max_steps=limit)
        require(last['step']==limit,'Training did not reach the declared budget')
    else:
        require((directory/'last.pt').is_file(),'Missing legacy final resume checkpoint')
        last=torch.load(directory/'last.pt',map_location='cpu',weights_only=False)
        limit=cfg['train']['update_steps' if method else 'encoder_steps'];validate_resume(last,limit)
        require(last['step']==limit,'Legacy training did not reach the declared budget')
        selected=torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
    validate_selected_pair(selected,last,cfg['train']['validate_every'],limit)
    require(done.get('best_validation_loss')==selected['validation_loss'],'Completed validation score mismatch')
    require(done.get('trainable_parameters')==sum(v.numel() for v in selected['model'].values()),'Completed parameter count mismatch')
    require(done.get('meter')==last['meter'],'Completed training meter mismatch')
    require(isinstance(done.get('elapsed_seconds'),(int,float)) and math.isfinite(done['elapsed_seconds']) and
            done['elapsed_seconds']>=last['elapsed_seconds'],'Completed training time mismatch')
    return done


def evaluation_identity(root, cfg, data, seed, method):
    manifest_path=Path(root)/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    return identity(cfg, data['sha256'], seed, 'evaluation', method,
                    sha(Path(root)/f'seed_{seed}/encoder/best.pt'),
                    sha(Path(root)/f'seed_{seed}/{method}/best.pt') if method in cfg['methods'] else None,
                    source_sha=digest(manifest['source_sha256']) if manifest else None,
                    schema_version=manifest.get('schema_version',SCHEMA) if manifest else SCHEMA)


def schedules(cfg):
    return ['random'] if cfg['protocol'] == 'flip_only' else cfg['evaluation']['schedules']


def check_answers(prediction, n):
    require(isinstance(prediction, str) and len(prediction) == n and set(prediction) <= {'0','1'}, 'Malformed prediction')
    return list(map(int, prediction))


def valid_duration(seconds):
    return type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0


def validate_meter(meter, label):
    require(isinstance(meter, dict) and all(isinstance(key, str) and type(count) is int and count >= 0
                                          for key, count in meter.items()), f'Invalid {label} meter')


def validate_cost(cost, p, cell, schedule, cfg, use_teacher):
    require((cost.get('program_id'), cost.get('cell'), cost.get('schedule')) == (p.template_hash(), cell, schedule), 'Cost case mismatch')
    maximum = max(cfg['evaluation']['horizons'])
    updates = cost.get('updates')
    queries = cost.get('all_node_queries')
    require(type(updates) is int and updates == maximum and type(queries) is int and queries == p.n*(maximum+1),
            'Query/update cost budget mismatch')
    for key in ('encode_and_initial_query_seconds','update_seconds','query_seconds','verification_seconds',
                'teacher_forcing_diagnostic_seconds','model_inference_seconds','total_audited_seconds'):
        require(valid_duration(cost.get(key)), f'Invalid cost: {key}')
    main = sum(cost[k] for k in ('encode_and_initial_query_seconds','update_seconds','query_seconds'))
    require(math.isclose(cost['model_inference_seconds'], main, rel_tol=1e-10, abs_tol=1e-9), 'Inference timing sum mismatch')
    teacher_seconds = cost['teacher_forcing_diagnostic_seconds']
    teacher_meter = cost.get('teacher_forcing_meter')
    total = main+cost['verification_seconds']+teacher_seconds
    require(math.isclose(cost['total_audited_seconds'], total, rel_tol=1e-10, abs_tol=1e-9), 'Audited timing sum mismatch')
    require(type(cost['peak_persistent_state_tensor_and_explicit_text_bytes']) is int and cost['peak_persistent_state_tensor_and_explicit_text_bytes']>0,'Invalid persistent state bytes')
    validate_meter(cost.get('meter'), 'inference')
    validate_meter(teacher_meter, 'teacher forcing')
    require(use_teacher or (teacher_seconds == 0 and not teacher_meter), 'Unexpected teacher forcing cost')


RESOURCE_FIELDS=('cuda_peak_allocated_bytes','process_rss_highwater_bytes','auxiliary_law_evaluation_seconds',
                 'shared_model_parameter_bytes','shared_model_buffer_bytes','updater_parameter_bytes',
                 'capacity_matched','symbolic_oracle','query_policy')


def validate_resources(root,cfg,data,seed,method,result,ledger,version):
    root=Path(root);manifest_path=root/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'device':'cpu'}
    require(result['capacity_matched']==(method in cfg['methods'] or method=='copy') and result['symbolic_oracle']==(method=='symbolic'),'Wrong method resource classification')
    require(result['regime']==('strict_one_transition' if cfg['train']['horizon']==1 else f'rollout_K{cfg["train"]["horizon"]}'),'Wrong training regime')
    require(result['evidence_class']==cfg['evidence_class'],'Wrong evidence label')
    for key in ('shared_model_parameter_bytes','shared_model_buffer_bytes','updater_parameter_bytes','process_rss_highwater_bytes'):
        require(type(result[key]) is int and result[key]>=0,f'Invalid resource header: {key}')
    require(result['shared_model_parameter_bytes']>0 and (result['updater_parameter_bytes']>0)==(method in cfg['methods']),'Invalid parameter bytes')
    law_seconds=sum(v['seconds'] for v in result['laws'])
    aggregate_law_seconds = result.get('auxiliary_law_evaluation_seconds')
    require(valid_duration(aggregate_law_seconds), 'Invalid aggregate law duration')
    require(math.isclose(aggregate_law_seconds,law_seconds,rel_tol=1e-10,abs_tol=1e-9),'Law timing aggregate mismatch')
    if version>=2:
        policy={'batch_limit':cfg['model']['query_batch'],'all_nodes':True,'order':'same seeded permutation after update','cache_query_policy':'clone per batch'}
        require(result['query_policy']==policy,'Query batching policy mismatch')
    measurements=[result['cuda_peak_allocated_bytes']]+[v['cuda_peak_allocated_bytes'] for v in result['costs']]
    if version>=3:measurements.extend(v['cuda_peak_allocated_bytes'] for v in result['laws'])
    if manifest['device']=='cpu':require(all(v is None for v in measurements),'CPU run declares CUDA allocation')
    else:require(all(type(v) is int and v>=0 for v in measurements),'Invalid CUDA memory measurement')
    if version>=3:
        expected=evaluation_identity(root,cfg,data,seed,method)
        require(ledger.get('identity')==expected and ledger.get('resources')=={k:result[k] for k in RESOURCE_FIELDS},'Resource headers differ from recorded measurements')
        expected_hashes={k:v for k,v in result['raw_shards'].items() if not k.endswith('_measurements.json')}
        require(ledger.get('raw_case_hashes')==expected_hashes,'Measurement ledger belongs to different case shards')
        encoder_expected=identity(cfg,data['sha256'],seed,'encoder',source_sha=digest(manifest['source_sha256']) if 'source_sha256' in manifest else None)
        encoder=read_checkpoint(root/f'seed_{seed}/encoder/best.pt',encoder_expected)
        layout=encoder['model_layout']
        require(result['shared_model_parameter_bytes']==sum(v['bytes'] for v in layout['parameters'].values()) and
                result['shared_model_buffer_bytes']==sum(v['bytes'] for v in layout['buffers'].values()),'Shared model bytes differ from checkpoint layout')
        if method in cfg['methods']:
            update_expected=identity(cfg,data['sha256'],seed,'updater',method,sha(root/f'seed_{seed}/encoder/best.pt'),
                                     source_sha=digest(manifest['source_sha256']) if 'source_sha256' in manifest else None)
            update=read_checkpoint(root/f'seed_{seed}/{method}/best.pt',update_expected)
            require(result['updater_parameter_bytes']==sum(v['bytes'] for v in update['model_layout']['parameters'].values()),'Updater bytes differ from checkpoint layout')
        if manifest['device']!='cpu':require(result['cuda_peak_allocated_bytes']==max(measurements[1:]),'CUDA peak aggregation mismatch')


def validate_trajectory(shard, entry, cfg, seed, method, cell, schedule, number, expected_identity=None):
    if expected_identity is not None:
        require(shard.get('identity') == expected_identity, 'Prediction shard identity mismatch')
    seed_case = int(digest([cfg['data_seed'],entry['id'],schedule])[:12],16)
    case = sample_case(entry, random.Random(seed_case), max(cfg['evaluation']['horizons']), cfg['protocol'], schedule)
    p = case['program']; x = list(case['initial'])
    require((shard.get('program_id'),shard.get('cell'),shard.get('schedule'),shard.get('seed_case')) ==
            (entry['id'],cell,schedule,seed_case), 'Trajectory case identity mismatch')
    require(shard['initial_inputs'] == x, 'Initial assignments differ from frozen case')
    edits = [{k:v for k,v in e.items() if k != 'old_private'} for e in case['edits']]
    require(shard['public_edits'] == edits, 'Edits differ from frozen case/protocol')
    trace = shard['prediction_trace']; teacher = shard['teacher_forced_prediction_trace']
    require(len(trace) == len(edits)+1, 'Incomplete prediction trajectory')
    use_teacher = method in cfg['methods'] and number < cfg['evaluation'].get('teacher_forced_programs',0)
    require(len(teacher) == (len(edits) if use_teacher else 0), 'Incomplete or unexpected teacher diagnostic')
    metric = TrajectoryMetrics(evaluate(p,x), check_answers(trace[0],p.n)); expected_rows = []
    for t,(e,text) in enumerate(zip(edits,trace[1:]),1):
        before = evaluate(p,x); x = apply_edit(x,e['index'],e['new']); truth = evaluate(p,x)
        metric.step(truth,check_answers(text,p.n),p.reachable(e['index']))
        teacher_scores = one_step_scores(before,truth,check_answers(teacher[t-1],p.n)) if use_teacher else None
        if t in cfg['evaluation']['horizons']:
            expected_rows.append({'program_id':entry['id'],'cell':cell,'family':p.family,'nodes':p.n,
                                  'schedule':schedule,'horizon':t,'seed':seed,'method':method,
                                  'teacher_forced_diagnostic':teacher_scores,**metric.snapshot()})
    require(shard['records'] == expected_rows, 'Prediction shard metrics/metadata differ from recomputed values')
    validate_cost(shard['cost'],p,cell,schedule,cfg,use_teacher)
    return expected_rows


def validate_laws(shard, entry, cfg, cell, expected_identity=None):
    if expected_identity is not None:
        require(shard.get('identity') == expected_identity, 'Law shard identity mismatch')
    p = Program.from_dict(entry['program']); rng = random.Random(int(digest([cfg['data_seed'],entry['id'],'laws'])[:12],16))
    x = [rng.randrange(2) for _ in range(p.roots)]
    require(shard['program_id'] == entry['id'] and shard['cell'] == cell and shard['initial_inputs'] == x, 'Law case mismatch')
    require(valid_duration(shard.get('seconds')), 'Invalid law duration')
    validate_meter(shard.get('meter'), 'law')
    if cfg['protocol'] == 'flip_only':
        require(shard['results'] == {'skipped':'Absolute-assignment laws are not legal under a guaranteed-flip promise'}, 'Illegal flip-only law')
        return
    i,j = rng.sample(range(p.roots),2); a=rng.randrange(2); b=rng.randrange(2)
    plans = {'noop':([(i,x[i])],[]),'repeat':([(i,a),(i,a)],[(i,a)]),
             'overwrite':([(i,a),(i,b)],[(i,b)]),'commute':([(i,a),(j,b)],[(j,b),(i,a)]),
             'restore':([(i,a),(i,x[i])],[])}
    require(set(shard['results']) == set(plans), 'Law coverage mismatch')
    for name,(left,right) in plans.items():
        value = shard['results'][name]; truths=[]
        for edits in (left,right):
            current = list(x)
            for target,new in edits: current=apply_edit(current,target,new)
            truths.append(evaluate(p,current))
        require(truths[0] == truths[1], 'Invalid algebraic law plan')
        require(value['left_edits'] == [list(e) for e in left] and value['right_edits'] == [list(e) for e in right], 'Law edits mismatch')
        answers=[]
        for key in ('left_answers','right_answers'):
            row=value[key];require(len(row)==p.n and all(type(v) is int and v in (0,1) for v in row), 'Malformed law answers');answers.append(row)
        expected={**law_result(*answers,truths[0]),'left_answers':answers[0],'right_answers':answers[1],
                  'oracle_answers':truths[0],'left_edits':[list(e) for e in left],'right_edits':[list(e) for e in right]}
        require(value == expected, 'Law result/oracle mismatch')


def evaluation_case_plan(cfg,data,seed,method):
    """Ordered paths and case descriptors for the frozen evaluation protocol."""
    expected_files={}
    for cell in CELLS:
        for number,entry in enumerate(data['splits'][cell]):
            for schedule in schedules(cfg):
                relative=f'seed_{seed}/evaluation/{method}_shards/{cell}_{entry["id"]}_{schedule}.json'
                expected_files[relative]=('trajectory',entry,cell,schedule,number)
            if (method in cfg['methods'] or method=='copy') and cfg['evaluation']['laws'] and number<cfg['evaluation']['law_programs']:
                relative=f'seed_{seed}/evaluation/{method}_shards/{cell}_{entry["id"]}_laws.json'
                expected_files[relative]=('laws',entry,cell,None,number)
    return expected_files


def read_evaluation_cases(root,cfg,seed,method,expected_files,hashes,expected_identity,*,before_case=None):
    rows=[];costs=[];laws=[]
    for relative,(kind,entry,cell,schedule,number) in expected_files.items():
        if before_case is not None:before_case()
        shard=read_checked_json(root/relative,hashes[relative],f'Shard checksum mismatch: {relative}')
        if kind=='trajectory':
            rows.extend(validate_trajectory(shard,entry,cfg,seed,method,cell,schedule,number,expected_identity));costs.append(shard['cost'])
        else:
            validate_laws(shard,entry,cfg,cell,expected_identity);laws.append(shard)
    if method=='symbolic': require(all(r['whole_state_exact'] and r['whole_trajectory_exact'] for r in rows), 'Symbolic reference incorrect')
    return rows,costs,laws


def validate_evaluation(root,cfg,data,seed,method,result,strict_identity=False):
    root=Path(root); expected_identity=evaluation_identity(root,cfg,data,seed,method) if strict_identity else None
    if strict_identity: require(result.get('identity') == expected_identity, 'Evaluation identity mismatch')
    require(result.get('status')=='complete' and result.get('method')==method and result.get('seed')==seed, 'Evaluation header mismatch')
    require(result.get('protocol')==cfg['protocol'] and result.get('data_sha256')==data['sha256'], 'Evaluation protocol/data mismatch')
    require(result.get('encoder_sha256')==sha(root/f'seed_{seed}/encoder/best.pt'), 'Evaluation encoder mismatch')
    manifest_path=root/'manifest.json';manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    version=manifest.get('schema_version',SCHEMA if strict_identity else 1)
    plan=evaluation_case_plan(cfg,data,seed,method)
    directory=root/f'seed_{seed}/evaluation/{method}_shards'
    measurement=f'seed_{seed}/evaluation/{method}_shards/{method}_measurements.json'
    expected=set(plan)|({measurement} if version>=3 else set())
    hashes=result['raw_shards']
    require(set(hashes)==expected, 'Raw prediction/law coverage mismatch')
    require({str(p.relative_to(root)) for p in directory.glob('*.json')}==expected, 'Unexpected/missing shard files')
    rows,costs,laws=read_evaluation_cases(root,cfg,seed,method,plan,hashes,expected_identity)
    ledger=read_checked_json(root/measurement,hashes[measurement],f'Shard checksum mismatch: {measurement}') if version>=3 else None
    require(result['records']==rows, 'Aggregate metrics differ from raw prediction shards')
    require(result['costs']==costs and result['laws']==laws, 'Aggregate costs/laws differ from raw shards')
    validate_resources(root,cfg,data,seed,method,result,ledger,version)
    return True
