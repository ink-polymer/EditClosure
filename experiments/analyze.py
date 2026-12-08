"""Program-cluster paired analysis, never node-level pseudoreplication."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp,TemporaryDirectory

import numpy as np

from .io import atomic_json,seed_lock,sha,sync_parent

PRIMARY=('changed','unchanged','accuracy','whole_state_exact','whole_trajectory_exact','retention','initial_accuracy','initial_exact')
# int64 indices plus float64 sampled values: about 16 MiB per batch.
_BOOTSTRAP_BATCH_ELEMENTS=1<<20
_CURVE_FILES=('rollout_curves.png','rollout_curves.svg','figure_provenance.json')
_DIAGNOSTIC_FILES=('algebraic_laws.csv','costs.csv','first_failure.csv','survival.csv','teacher_forced_diagnostic.csv')


def program_values(records,metric):
    groups=defaultdict(list)
    for row in records:
        if row.get(metric) is not None:groups[row['program_id']].append(float(row[metric]))
    # All schedules/repeated episodes from a graph stay inside one cluster.
    # Single-observation clusters need no NumPy array/reduction. sum also keeps
    # NumPy's +0.0 result for a lone -0.0; repeated observations keep its reduction.
    return {p:float(sum(values)) if len(values)==1 else float(np.mean(values)) for p,values in groups.items()}


def bootstrap(values,rng,repetitions=2000):
    values=np.asarray(values,dtype=float)
    if len(values)==0:return None
    batch=max(1,_BOOTSTRAP_BATCH_ELEMENTS//len(values))
    if repetitions<=batch:
        # Keep the original single-allocation path for small populations.
        draws=np.mean(values[rng.integers(0,len(values),size=(repetitions,len(values)))],axis=1)
    else:
        draws=np.empty(repetitions,dtype=float)
        for start in range(0,repetitions,batch):
            count=min(batch,repetitions-start)
            # Preserve row order and RNG consumption; never split a program draw.
            draws[start:start+count]=np.mean(values[rng.integers(0,len(values),size=(count,len(values)))],axis=1)
    return {'mean':float(np.mean(values)),'ci_low':float(np.quantile(draws,.025)),
            'ci_high':float(np.quantile(draws,.975)),'programs':len(values)}


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def curves_match_summary(directory, summary_sha):
    try:
        provenance = json.loads((directory/'figure_provenance.json').read_bytes())
    except (FileNotFoundError,ValueError):
        return False
    return (isinstance(provenance,dict) and provenance.get('input')=='summary.csv'
            and provenance.get('sha256')==summary_sha
            and all((directory/name).is_file() for name in _CURVE_FILES))


def publish_analysis(staging, directory, plots):
    """Replace managed exports, restoring the previous files on publish errors."""
    required = ['summary.csv','summary.json']
    if plots:
        required.extend(_CURVE_FILES)
    for name in required:
        if not (staging/name).is_file():
            raise FileNotFoundError(f'Missing generated analysis output: {name}')

    names = ['summary.csv', *_DIAGNOSTIC_FILES]
    if plots or not curves_match_summary(directory,sha(staging/'summary.csv')):
        names.extend(_CURVE_FILES)
    names.append('summary.json')

    # Reject occupied output paths before changing any of the other exports.
    for name in names:
        target = directory/name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise FileExistsError(f'Analysis output is not a regular file: {target}')

    backup = Path(mkdtemp(prefix='.analysis-backup-',dir=directory))
    applied = []
    preserve_backup = False
    try:
        # Replacing a pathname leaves these hard links to the old bytes intact.
        for name in names:
            target = directory/name
            if target.is_file():
                os.link(target,backup/name)

        for name in names:
            source, target = staging/name, directory/name
            applied.append(name)
            if source.is_file():
                source.replace(target)
            else:
                target.unlink(missing_ok=True)
        sync_parent(directory/'summary.json')
    except BaseException:
        if applied:
            try:
                for name in reversed(applied):
                    previous, target = backup/name, directory/name
                    if previous.is_file():
                        if not target.exists() or not previous.samefile(target):
                            previous.replace(target)
                    else:
                        target.unlink(missing_ok=True)
                sync_parent(directory/'summary.json')
            except BaseException as restore_error:
                preserve_backup = True
                raise RuntimeError(f'Analysis rollback was interrupted. Remaining backups: {backup}') from restore_error
        raise
    finally:
        if not preserve_backup:
            shutil.rmtree(backup)


def export_diagnostic_tables(files,directory):
    costs=defaultdict(list);failures=defaultdict(list);teacher=defaultdict(list)
    for file in files:
        for row in file['costs']:
            if row['schedule']=='random':costs[(file['method'],file['seed'],row['cell'])].append(row)
        max_h=max(row['horizon'] for row in file['records'])
        for row in file['records']:
            if row['schedule']!='random':continue
            if row['horizon']==max_h:failures[(file['method'],file['seed'],row['cell'],max_h)].append(row)
            if row['teacher_forced_diagnostic'] is not None:
                teacher[(file['method'],file['seed'],row['cell'],row['horizon'])].append(row)
    cost_rows=[]
    fields=('encode_and_initial_query_seconds','update_seconds','query_seconds','verification_seconds',
            'teacher_forcing_diagnostic_seconds','model_inference_seconds','total_audited_seconds',
            'peak_persistent_state_tensor_and_explicit_text_bytes','all_node_queries','updates')
    for (method,seed,cell),rows in costs.items():
        item={'method':method,'seed':seed,'cell':cell,'programs':len(rows),'query_policy':'all-node audit'}
        item.update({'mean_'+key:float(np.mean([r[key] for r in rows])) for key in fields})
        item['mean_update_milliseconds']=float(np.mean([1000*r['update_seconds']/r['updates'] for r in rows]))
        item['mean_forward_flops_estimate']=float(np.mean([sum(v for k,v in r['meter'].items() if k.endswith('_forward_flops_estimate')) for r in rows]))
        cost_rows.append(item)
    failure_rows=[];survival=[]
    for (method,seed,cell,horizon),rows in failures.items():
        positions=[r['first_failure'] if r['first_failure'] is not None else horizon+1 for r in rows]
        failure_rows.append({'method':method,'seed':seed,'cell':cell,'horizon':horizon,'programs':len(rows),
               'initial_failures':sum(p==0 for p in positions),'failed_after_initial':sum(0<p<=horizon for p in positions),
               'right_censored':sum(p==horizon+1 for p in positions),
               'restricted_mean_correct_prefix_length_including_t0':float(np.mean(positions))})
        for t in range(horizon+1):survival.append({'method':method,'seed':seed,'cell':cell,'step':t,
                   'no_failure_through_step':float(np.mean([p>t for p in positions])),'programs':len(rows)})
    teacher_rows=[]
    for (method,seed,cell,horizon),rows in teacher.items():
        teacher_rows.append({'method':method,'seed':seed,'cell':cell,'horizon':horizon,'paired_programs':len(rows),
             'mean_teacher_forced_accuracy':float(np.mean([r['teacher_forced_diagnostic']['accuracy'] for r in rows])),
             'mean_free_running_accuracy_on_same_programs':float(np.mean([r['accuracy'] for r in rows])),
             'reset_advantage':float(np.mean([r['teacher_forced_diagnostic']['accuracy']-r['accuracy'] for r in rows]))})
    write_csv(directory/'costs.csv',cost_rows);write_csv(directory/'first_failure.csv',failure_rows)
    write_csv(directory/'survival.csv',survival);write_csv(directory/'teacher_forced_diagnostic.csv',teacher_rows)


def analyze(root:Path,plots=False,repetitions=2000):
    root=Path(root)
    if not root.is_dir():raise ValueError(f'Missing run directory: {root}')
    # Acquire before auditing so a waiting writer sees any results that arrived
    # while its predecessor was generating the report.
    with seed_lock(root/'.analysis.lock',blocking=True):
        return _analyze_locked(root,plots,repetitions)


def _analyze_locked(root,plots,repetitions):
    from .audit import read_audited_evaluations

    checked, config, evaluations = read_audited_evaluations(root)
    if not evaluations:raise ValueError('No completed evaluation records')
    files = [result for result, _ in evaluations.values()]
    grouped=defaultdict(list)
    for file in files:
        for row in file['records']:
            if row['schedule']=='random':grouped[(row['method'],row['cell'],row['horizon'],row['seed'])].append(row)
    # Python's data generator accepts signed integer seeds. Preserve every
    # previously valid bootstrap stream while admitting negative shifted seeds.
    bootstrap_seed=abs(config['data_seed']+8001)
    summaries=[];rng=np.random.default_rng(bootstrap_seed)
    for (method,cell,horizon,seed),records in sorted(grouped.items()):
        for metric in PRIMARY:
            values=program_values(records,metric)
            result=bootstrap(list(values.values()),rng,repetitions)
            summaries.append({'method':method,'cell':cell,'horizon':horizon,'seed':seed,'metric':metric,
                              'estimate':result,'support_programs':len(values)})
    # Pair programs AND model seeds. Seeds are separate trained replicates, not
    # independent extra program draws. First average each program's seed effects.
    comparisons=[]
    for candidate in ('preserve','align','preserve_align'):
        for cell in ('id','structure','size','joint'):
            for horizon in config['evaluation']['horizons']:
                for metric in PRIMARY:
                    diffs=defaultdict(list);seed_means=[];supports=[]
                    for seed in config['seeds']:
                        a=program_values(grouped.get((candidate,cell,horizon,seed),[]),metric)
                        b=program_values(grouped.get(('recurrent',cell,horizon,seed),[]),metric)
                        common=sorted(set(a)&set(b))
                        if common:seed_means.append(float(np.mean([a[p]-b[p] for p in common])))
                        supports.append({'seed':seed,'paired_programs':len(common),'candidate_only':len(set(a)-set(b)),'baseline_only':len(set(b)-set(a))})
                        for p in common:diffs[p].append(a[p]-b[p])
                    complete={p:float(np.mean(v)) for p,v in diffs.items() if len(v)==len(config['seeds'])}
                    estimate=bootstrap(list(complete.values()),rng,repetitions)
                    comparisons.append({'candidate':candidate,'baseline':'recurrent','cell':cell,'horizon':horizon,'metric':metric,
                         'paired_program_bootstrap':estimate,'model_seed_effect_means':seed_means,
                         'model_seed_effect_sd':float(np.std(seed_means,ddof=1)) if len(seed_means)>1 else None,
                         'supports':supports,'complete_seed_programs':len(complete)})
    stress=defaultdict(list);law_groups=defaultdict(list)
    for file in files:
        for row in file['records']:
            if row['schedule']!='random':stress[(row['method'],row['cell'],row['schedule'],row['horizon'],row['seed'])].append(row)
        for record in file['laws']:
            if 'skipped' in record['results']:continue
            for name,law in record['results'].items():law_groups[(file['method'],record['cell'],file['seed'],name)].append(law)
    stress_rows=[]
    for (method,cell,schedule,horizon,seed),records in stress.items():
        for metric in PRIMARY:
            values=program_values(records,metric)
            stress_rows.append({'method':method,'cell':cell,'schedule':schedule,'horizon':horizon,'seed':seed,'metric':metric,
                                'estimate':bootstrap(list(values.values()),rng,repetitions)})
    law_rows=[{'method':method,'cell':cell,'seed':seed,'law':name,'programs':len(values),
               'agreement':float(np.mean([v['agreement'] for v in values])),
               'agreement_and_both_correct':float(np.mean([v['agreement_and_both_correct'] for v in values]))}
               for (method,cell,seed,name),values in law_groups.items()]
    report={'evidence_audit_complete':checked['complete'],'evidence_audit_missing':checked['missing'],'evidence_class':config['evidence_class'],'bootstrap_seed':bootstrap_seed,'summaries':summaries,'paired_comparisons':comparisons,
            'stress_summaries':stress_rows,'law_summaries':law_rows,
            'uncertainty':'95% percentile bootstrap over paired program clusters after averaging effects across the declared model seeds; model-seed SD reported separately. This CI does not integrate population uncertainty over model seeds.',
            'missing_policy':'Absent changed/retention denominators remain null; no zero imputation. Incomplete seed pairs are excluded and their counts are reported.',
            'input_files':{relative: checksum for relative, (_, checksum) in evaluations.items()},
            'pretrained_backend_exercised':config['model']['backend']=='hf' and not config['model'].get('hf_random_contract_test',False),
            'conditional_retention_warning':'Retention conditions on each model\'s own previous correctness set. Its pairwise difference is diagnostic and does not use identical node populations.',
            'warning':'The evidence_class is a run configuration label, not a certification of scientific superiority or four-point quality.'}
    directory=root/'analysis';directory.mkdir(exist_ok=True)
    # Generate everything before touching the last published report. Staging in
    # the destination directory also keeps the replacements on one filesystem.
    with TemporaryDirectory(prefix='.analysis-',dir=directory) as folder:
        staging=Path(folder)
        with (staging/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['method','cell','horizon','seed','metric','mean','ci_low','ci_high','programs'])
            writer.writeheader()
            for row in summaries:writer.writerow({k:row[k] for k in ('method','cell','horizon','seed','metric')}| (row['estimate'] or {'mean':None,'ci_low':None,'ci_high':None,'programs':0}))
        write_csv(staging/'algebraic_laws.csv',law_rows)
        export_diagnostic_tables(files,staging)
        if plots:plot_curves(summaries,staging,config)
        atomic_json(staging/'summary.json',report)

        publish_analysis(staging,directory,plots)
    return report


def plot_curves(rows,directory,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'recurrent':'#0072B2','preserve':'#E69F00','align':'#009E73','preserve_align':'#CC79A7'}
    markers={'recurrent':'o','preserve':'s','align':'^','preserve_align':'D'}
    with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(2,4,figsize=(12,5.5),layout='constrained',sharex=True,sharey=True)
        for col,cell in enumerate(('id','structure','size','joint')):
            for rownum,metric in enumerate(('changed','unchanged')):
                ax=axes[rownum,col]
                for method in cfg['methods']:
                    xs=[];ys=[]
                    for horizon in cfg['evaluation']['horizons']:
                        estimates=[r['estimate']['mean'] for r in rows if r['method']==method and r['cell']==cell and r['horizon']==horizon and r['metric']==metric and r['estimate'] is not None]
                        xs.append(horizon);ys.append(float(np.mean(estimates)) if estimates else np.nan)
                    ax.plot(xs,ys,color=colors[method],marker=markers[method],label=method,linewidth=1.4)
                ax.set_xscale('log',base=2);ax.set_ylim(0,1);ax.grid(alpha=.2)
                if rownum==0:ax.set_title(cell)
                if col==0:ax.set_ylabel(metric+' accuracy')
                if rownum==1:ax.set_xlabel('Update number')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=4)
        fig.suptitle(cfg['evidence_class']+' — program means; raw seed results in CSV',fontsize=11)
        try:
            fig.savefig(directory/'rollout_curves.png',dpi=180)
            fig.savefig(directory/'rollout_curves.svg')
        finally:
            plt.close(fig)
    atomic_json(directory/'figure_provenance.json',{'input':'summary.csv','sha256':sha(directory/'summary.csv'),
          'aggregation':'Mean of per-seed program means; no smoothing; missing data left as gaps',
          'uncertainty':'Curves show means only. Paired program-bootstrap CIs and model-seed SD are in summary.json.',
          'alt_text':'Changed-node and unchanged-node accuracy versus update number, across four structural/size conditions. Colors and markers both distinguish methods.',
          'publisher_requirements':'No venue-specific compliance is claimed.'},replace=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--plots',action='store_true');args=ap.parse_args()
    result=analyze(args.run,args.plots)
    print(json.dumps({'summaries':len(result['summaries']),'comparisons':len(result['paired_comparisons'])}))
