"""Upper bounds for any response-dependent veto of the frozen linguistic proposals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import verify_frames_reference_language as audit


job,replay=audit.job,audit.replay
FAMILY=job.FAMILY+128


def run(args):
    root=job.ROOT
    prev,engine,study,route=job.prev,job.engine,job.study,job.route
    roster=engine.run.ranking.check_inputs(args)
    base_path=route.ROOT/'rows.json'
    verified=prev.read(root/'verification.json')
    assert sha(root/'scores.json')==verified['scores']
    lock=prev.read(root/'choices.json')
    assert sha(root/'heads.joblib')==lock['heads']
    rows=prev.read(root/'rows.json')
    assert sha(root/'rows.json')==prev.read(root/'scores.json')['rows']
    originals=prev.read(base_path)
    assert sha(base_path)==prev.read(root/'protocol.json')['previous_actions']
    opens=[r for r in rows if any(o['license_possible'] for o in r['options'])]
    if any(o['license_possible']>1 for r in opens for o in r['options']):
        raise ValueError('This certificate requires at most one licensed reference per address.')
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),
            joblib.load(study.PARENT/'heads.joblib'))
    gates,_=joblib.load(job.owner.ROOT/'models.joblib')
    src={(tuple(r['key']),r['i']):{s:r[s] for s in ('ids','p','start','fold')}
         for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    controls=list(job.ARMS[1:])
    modes=('shared_veto','separate_favorable_veto')
    units=[];matrices={mode:[] for mode in modes};clusters=defaultdict(Counter)
    trace=[]; visits=0
    for n,(rec,r,b,key) in enumerate(zip(prev.audit.records(args.inputs),rows,originals,roster,strict=True)):
        assert key==r['key']==b['key']
        units.append(dict(key=[(key[0],)],endpoints=r['labels']))
        clusters[key[0]]['denominator']+=r['labels']
        options={mode:[] for mode in modes}
        if any(o['license_possible'] for o in r['options']):
            pub=study.design.public_record(rec)[0].original[0][0]
            opts=route.address_tests(rec,tuple(r['options'][0]['q']),assets,src)
            refs=job.language.describe(pub,[src[pub.key,i] for i in range(len(pub.links))])
            p=[np.array(x) for x in lock['priors'][str(n)]]
            head=(prev.base.run.partition(key[0])+1)%3
        for j,(o,old) in enumerate(zip(r['options'],b['options'],strict=True)):
            q=tuple(o['q']);N=o['n']
            assert old['q']==o['q']
            off={a:replay.points(old['original'][a],N) for a in job.ARMS}
            corrections={a:[Fraction(),Fraction()] for a in job.ARMS}
            delta={mode:{a:[off['candidate'][m]-off[a][m] for m in (0,1)] for a in controls} for mode in modes}
            if o['license_possible']:
                opt=opts[j];assert q==opt['q']
                opt['tests']={i:job.owner.add_owner_features(t,q) for i,t in opt['tests'].items()}
                probes,_=job.proposals(opt,gates[head],p,refs)
                one=route.locked_record(rec,q)[0].original[0]
                native=prev.base.run.base.prev.native
                actual=native.read_log(one[1],q)
                target=native.target(one[2],pub)
                alpha=assets[5].get(q[1],{()});assert len(alpha)==N
                decode=replay.direct_decoder(rec,q,assets)
                count=prev.audit.count
                for value in alpha|{actual}:
                    active=[i for i,v in probes.items() if v.delta[v.field.column(value)]>.25]
                    if not active:continue
                    assert len(active)==1
                    mass=Fraction(3*N*(value==actual)+(value in alpha),4*N)
                    left,right=decode(value,{}),decode(value,probes)
                    gain={}
                    for a in job.ARMS:
                        l=count(left[a],q,value,target)[0]; h=count(right[a],q,value,target)[0]
                        gain[a]=[h[m]-l[m] for m in (0,1)]
                        for m in (0,1):corrections[a][m]+=mass*gain[a][m]
                    for a in controls:
                        for m in (0,1):
                            c,d=gain['candidate'][m],gain[a][m]
                            delta['shared_veto'][a][m]+=mass*max(0,c-d)
                            delta['separate_favorable_veto'][a][m]+=mass*(max(0,c)-min(0,d))
                    visits+=1
                    if any(any(g) for g in gain.values()):
                        trace.append(dict(key=key,j=j,reference=active[0],value=value,mass=str(mass),gain=gain))
            for a in job.ARMS:
                assert [x+y for x,y in zip(off[a],corrections[a],strict=True)]==list(replay.points(o['counts'][a],N))
            for mode in modes:options[mode].append(delta[mode])
        for mode in modes:
            best={a:[max(action[a][m] for action in options[mode]) for m in (0,1)] for a in controls}
            matrices[mode].append([[0.,0.],*[[-float(v) for v in best[a]] for a in controls]])
            for a in controls:clusters[key[0]][mode,a]+=best[a][1]
    assert visits==verified['checks']['replayed_values']
    panels={mode:prev.audit.stats.comparisons(units,np.array(matrix),dict(metrics=['state','copy_source'],
              controls=controls),FAMILY) for mode,matrix in matrices.items()}
    witnesses={mode:{a:audit.ceiling.witness([cl[mode,a] for cl in clusters.values()],
                 sum(cl['denominator']>0 for cl in clusters.values()),Fraction(1,40*FAMILY)) for a in controls}
               for mode in modes}
    atomic_json(root/'veto-ceiling.json',dict(code=sha(__file__),verified=sha(root/'verification.json'),
        family=FAMILY,roots=len(opens),values=visits,changed=trace,oracle=panels,witnesses=witnesses))
    print(root/'veto-ceiling.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
