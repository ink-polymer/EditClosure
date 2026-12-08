"""Frozen ID-only foundation gate; never select on OOD or long trajectories."""
import argparse
import json
import random
from fractions import Fraction
from pathlib import Path
import torch
from .checks import require
from .data import digest,sample_case,evaluate
from .integrity import identity,completion,SCHEMA
from .io import atomic_json,sha,read_frozen_run


def quality_identity(root,cfg,data,seed):
    manifest_path=Path(root)/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    return identity(cfg,data['sha256'],seed,'quality',encoder_sha=sha(Path(root)/f'seed_{seed}/encoder/best.pt'),
                    source_sha=digest(manifest['source_sha256']) if manifest else None,
                    schema_version=manifest.get('schema_version',SCHEMA) if manifest else SCHEMA)


def gate_passes(correct,total,exact,cases,majority,gate):
    require(type(total) is int and total>0 and type(cases) is int and cases>0,'Empty quality population')
    require(0<=correct<=total and 0<=majority<=total and 0<=exact<=cases,'Invalid quality counts')
    return (Fraction(correct,total)>=Fraction(str(gate['accuracy_min'])) and
            Fraction(exact,cases)>=Fraction(str(gate['exact_case_min'])) and
            Fraction(correct-majority,total)>=Fraction(str(gate['majority_gain_min'])))


def validate_quality(root,cfg,data,seed,record):
    gate=cfg['quality_gate'];require(record['identity']==quality_identity(root,cfg,data,seed),'Quality report identity mismatch')
    rng=random.Random(cfg['data_seed']+9107);planned=[];correct=total=ones=exact=0
    for entry in data['splits']['validation'][:gate['programs']]:
        for replicate in range(gate['replicates']):
            case=sample_case(entry,rng,1,cfg['protocol']);truth=evaluate(case['program'],case['initial'])
            planned.append((entry['id'],replicate,case['initial'],truth))
    require(len(record['records'])==len(planned) and bool(planned),'Quality case coverage mismatch')
    for observed,(pid,rep,x,truth) in zip(record['records'],planned):
        require(observed['program_id']==pid and observed['replicate']==rep and observed['initial']==x and observed['truth']==truth,'Quality truth/case mismatch')
        pred=observed['prediction'];require(len(pred)==len(truth) and all(type(v) is int and v in (0,1) for v in pred),'Malformed quality prediction')
        count=sum(a==b for a,b in zip(pred,truth));correct+=count;total+=len(truth);ones+=sum(truth);exact+=count==len(truth)
    metrics={'accuracy':correct/total,'exact_case_accuracy':exact/len(planned),
             'majority_label_reference_accuracy':max(ones,total-ones)/total}
    for key,value in metrics.items():require(record[key]==value,f'Quality metric mismatch: {key}')
    if record['identity']['schema_version']>=3:
        passed=gate_passes(correct,total,exact,len(planned),max(ones,total-ones),gate)
    else:
        passed=(metrics['accuracy']>=gate['accuracy_min'] and metrics['exact_case_accuracy']>=gate['exact_case_min'] and
                metrics['accuracy']-metrics['majority_label_reference_accuracy']>=gate['majority_gain_min'])
    require(record['passed']==passed and record['policy']==gate,'Quality gate decision mismatch')
    return passed


def require_quality(root,cfg,data,seed):
    if not cfg.get('quality_gate',{}).get('enabled',False):return
    path=Path(root)/f'seed_{seed}/encoder/initial_validation_quality.json'
    require(path.is_file(),'Run the ID quality stage before updater training/evaluation')
    require(validate_quality(root,cfg,data,seed,json.loads(path.read_text())),'ID encoder quality gate failed; downstream work stopped')


def run_quality(root,cfg,data,seed,device,allow_download=False):
    from .run import restore_encoder,read_all,ensure_running
    ensure_running(root,'quality_entry');completion(root,cfg,data,seed)
    gate=cfg.get('quality_gate',{})
    if not gate.get('enabled',False):return
    output=Path(root)/f'seed_{seed}/encoder/initial_validation_quality.json'
    if output.exists():require_quality(root,cfg,data,seed);return
    checkpoint=Path(root)/f'seed_{seed}/encoder/best.pt'
    core,_=restore_encoder(cfg,seed,device,checkpoint,allow_download,data['sha256']);core.freeze()
    rng=random.Random(cfg['data_seed']+9107);rows=[]
    with torch.no_grad():
        for entry in data['splits']['validation'][:gate['programs']]:
            for replicate in range(gate['replicates']):
                ensure_running(root,'quality')
                case=sample_case(entry,rng,1,cfg['protocol']);p,x=case['program'],case['initial']
                z=core.encode([p],[x]);qrng=random.Random(int(digest([cfg['data_seed'],entry['id'],replicate,'quality_queries'])[:12],16))
                rows.append({'program_id':entry['id'],'replicate':replicate,'initial':x,
                             'prediction':read_all(core,z,p.n,qrng),'truth':evaluate(p,x)})
    correct=sum(sum(a==b for a,b in zip(r['prediction'],r['truth'])) for r in rows);total=sum(len(r['truth']) for r in rows)
    ones=sum(sum(r['truth']) for r in rows);accuracy=correct/total;exact=sum(r['truth']==r['prediction'] for r in rows)/len(rows)
    majority=max(ones,total-ones)/total
    result={'identity':quality_identity(root,cfg,data,seed),'policy':gate,'split':'ID validation only',
            'accuracy':accuracy,'exact_case_accuracy':exact,'majority_label_reference_accuracy':majority,
            'passed':gate_passes(correct,total,sum(r['truth']==r['prediction'] for r in rows),len(rows),max(ones,total-ones),gate),
            'records':rows,'note':'Fixed foundation gate, no checkpoint reselection or OOD access.'}
    validate_quality(root,cfg,data,seed,result);atomic_json(output,result)
    require(result['passed'],'ID encoder quality gate failed; downstream work stopped')


def check_quality_run(root,seed):
    _,cfg,data,_=read_frozen_run(root)
    require(seed in cfg['seeds'],'Seed not declared in frozen config')
    completion(root,cfg,data,seed)
    require_quality(root,cfg,data,seed)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args();check_quality_run(args.run,args.seed)
