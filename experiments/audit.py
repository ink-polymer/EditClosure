"""Recompute every published metric and fail closed on incomplete evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import random
import sys

from .checks import require
from .io import atomic_json,source_manifest,read_frozen_run
from .data import Program,evaluate,apply_edit
from .integrity import completion,validate_evaluation


def audit(root,require_complete=False,write_report=True):
    report, _ = _audit(root, require_complete, write_report)
    return report


def read_audited_evaluations(root):
    """Return the frozen config and precisely the evaluations this audit checked."""
    evaluations = {}
    report, config = _audit(root, False, False, evaluations)
    return report, config, dict(sorted(evaluations.items()))


def _audit(root, require_complete, write_report, evaluations=None):
    root=Path(root);manifest,cfg,data,source_verification=read_frozen_run(root)
    live_source=source_manifest()
    ids=[];distributions={}
    for cell,entries in data['splits'].items():
        ops=Counter();depths=[];values=Counter();reach_sizes=[];changed_sizes=[]
        for entry in entries:
            p=Program.from_dict(entry['program'])
            require(p.template_hash()==entry['id'], 'Program fingerprint mismatch');ids.append(entry['id'])
            require(p.has_internal_diamond()==(cell in ('structure','joint')), 'Structure split mismatch')
            depth=[0]*p.roots
            for op,parents in p.rules:
                ops[op]+=1;depth.append(1+max((depth[j] for j in parents),default=0))
            depths.append(max(depth))
            rng=random.Random(int(entry['id'][:12],16))
            for _ in range(4):
                x=[rng.randrange(2) for _ in range(p.roots)];before=evaluate(p,x)
                j=rng.randrange(p.roots);after=evaluate(p,apply_edit(x,j,rng.randrange(2)))
                values.update(before);values.update(after)
                reach_sizes.append(len(p.reachable(j)));changed_sizes.append(sum(a!=b for a,b in zip(before,after)))
        distributions[cell]={'programs':len(entries),'operator_counts':dict(ops),
          'min_depth':min(depths),'max_depth':max(depths),'mean_depth':sum(depths)/len(depths),
          'sampled_value_counts':dict(values),'mean_structural_reach':sum(reach_sizes)/len(reach_sizes),
          'mean_changed_nodes':sum(changed_sizes)/len(changed_sizes)}
    require(len(ids)==len(set(ids)), 'Overlapping program templates')
    missing=[];matched=[];verified=[]
    for seed in cfg['seeds']:
        methods=cfg['methods']+cfg['baselines']
        evaluation_dir=root/f'seed_{seed}'/'evaluation'
        # An evaluation published later belongs to the next audit. Check its
        # prerequisites only if the evaluation was already visible here.
        published={method for method in methods if (evaluation_dir/f'{method}.json').is_file()}
        done=completion(root,cfg,data,seed,required=False)
        if done is None:missing.append(f'seed_{seed}/encoder/complete.json')
        quality_ready=True
        if cfg.get('quality_gate',{}).get('enabled',False):
            from .quality import validate_quality
            quality=root/f'seed_{seed}/encoder/initial_validation_quality.json'
            if not quality.exists():
                missing.append(str(quality.relative_to(root)))
                quality_ready=False
            else:require(validate_quality(root,cfg,data,seed,json.loads(quality.read_text())), 'ID foundation gate did not pass')
        comparisons=[]
        completed_methods=set()
        for method in cfg['methods']:
            record=completion(root,cfg,data,seed,method,required=False)
            if record is None:missing.append(f'seed_{seed}/{method}/complete.json')
            else:
                comparisons.append(record)
                completed_methods.add(method)
        if comparisons:
            for key in ('trainable_parameters','initial_updater_sha256','encoder_sha256','training_transitions','query_supervision_events'):
                require(len({str(r[key]) for r in comparisons})==1, f'Unmatched methods: {seed}, {key}')
            require(all(r['teacher_identity']==comparisons[0]['teacher_identity'] for r in comparisons), 'Teacher cache mismatch across methods')
            matched.append({'seed':seed,'methods':len(comparisons),'updater_trainable_parameters':comparisons[0]['trainable_parameters']})
        for method in methods:
            path=evaluation_dir/f'{method}.json'
            if method not in published:missing.append(str(path.relative_to(root)));continue
            require(done is not None,'Evaluation has no completed encoder: '+str(path))
            require(quality_ready,'Evaluation has no ID quality receipt: '+str(path))
            require(method in completed_methods or method in cfg['baselines'],
                    'Evaluation has no completed updater: '+str(path))
            payload = path.read_bytes()
            result = json.loads(payload)
            validate_evaluation(root,cfg,data,seed,method,result,strict_identity=manifest.get('schema_version',1)>=2)
            relative = str(path.relative_to(root))
            verified.append(relative)
            if evaluations is not None:
                evaluations[relative] = (result, hashlib.sha256(payload).hexdigest())
    expected_paths={f'seed_{seed}/evaluation/{method}.json' for seed in cfg['seeds'] for method in cfg['methods']+cfg['baselines']}
    require({str(p.relative_to(root)) for p in root.glob('seed_*/evaluation/*.json')}<=expected_paths, 'Unexpected evaluation file')
    if require_complete and missing:raise ValueError(f'Incomplete run: {missing}')
    report={'complete':not missing,'missing':missing,'template_overlap':False,'structure_motif_contract':True,
            'run_source_verification':source_verification,'auditor_live_source_sha256':live_source,
            'metrics_recomputed_from_raw_predictions':True,'aggregate_raw_binding_verified':True,
            'raw_coverage_verified':True,'resource_headers_bound':manifest.get('schema_version',1)>=3,'laws_recomputed':True,'data_distributions':distributions,
            'verified_evaluation_files':verified,'matched_main_comparisons':matched,
            'strict_one_transition':cfg['train']['horizon']==1,'evidence_class':cfg['evidence_class'],
            'pretrained_weights_exercised':bool(verified) and cfg['model']['backend']=='hf' and not cfg['model'].get('hf_random_contract_test',False),
            'python_optimization_level':sys.flags.optimize,'evidence_schema_version':manifest.get('schema_version',1),
            'performance_superiority_established':False,'four_point_quality_established':False}
    if write_report:atomic_json(root/'audit.json',report,replace=True)
    return report, cfg


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--require-complete',action='store_true')
    ap.add_argument('--no-write-report',action='store_true');a=ap.parse_args()
    print(json.dumps(audit(a.run,a.require_complete,write_report=not a.no_write_report),indent=2))
