"""Joint terminal-state and referent compatibility after one committed historical read."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import edit_closure_frames_terminal_source as model

old, run, job = model.old, model.run, model.job
routing = old.routing
ROOT = old.ROOT / 'joint-terminal-source'
FAMILY = old.FAMILY + 128
ARMS = (*run.ARMS, 'without_joint_veto', 'direct_channel', 'parent_at_read',
        'independent_joint_veto', 'trippy_joint_veto', 'coordinate_oracle')


def source_schedule(records, parents):
    rows = []
    for rec, row in zip(records, parents, strict=True):
        frame = run.study.design.public_record(rec)[0]
        pub = frame.original[0][0]
        assert list(pub.key) == row['key']
        menu = sorted(pub.menu)
        j = run.engine.random_index(pub.key, 'terminal-source-assigned-field-v1', len(menu))
        rows.append(dict(key=row['key'], q=menu[j]))
    return rows


def fit_channels(records, parents, schedule, priors, assets):
    samples = defaultdict(list)
    stats = [Counter() for _ in range(3)]
    for rec, row, assigned in zip(records, parents, schedule, strict=True):
        q = tuple(assigned['q'])
        tests = model.public_menus(rec, priors, assets, [q]).get(q, [])
        report, (state, sources) = old.single_cell(rec, q)
        k = row['rotation']
        for t in tests:
            j = t.ids.index(sources[t.i])
            a = t.predicate.column(state.get(q[1], ()))
            b = t.predicate.column(report)
            samples[k].append((t.features[j], a, b, 1 / len(tests)))
            stats[k][f'state{a}_report{b}'] += 1
    return {k:model.fitting(samples[k]) for k in range(3)}, stats


def option(q):
    return dict(q=q, slot=q[1], i=None, links=0, peak=0., clean_gain=0., noise_gain=0.,
                clean_licenses=0., noise_licenses=0.)


def estimated_gain(arm):
    return .75 * arm['clean_gain'] + .25 * arm['noise_gain']


def nominate(tests, head, paired, menu, anchor):
    estimates = model.estimates(tests, head)
    actions = {anchor:option(anchor)}
    for q, group in tests.items():
        for t in group:
            original = np.asarray(menu.priors[menu.pub.key, t.i]['p'])
            _, _, obs = model.decision(t, paired[t.i], original, estimates[q,t.i])
            if obs['peak'] <= .25:
                continue
            a = dict(q=q, i=t.i, **obs)
            if q not in actions or estimated_gain(a) > estimated_gain(actions[q]):
                actions[q] = a
    alt = [q for q in actions if q != anchor]
    backup = min(alt, key=lambda q:(-estimated_gain(actions[q]),q)) if alt else None
    return [actions[anchor]] + ([actions[backup]] if backup else [])


def schedule_fields(records, parents, priors, assets, heads, channels, old_choices):
    schedule = []
    for rec, row, parent in zip(records, parents, old_choices, strict=True):
        k = row['rotation']
        menu = routing.search.FrameMenu(rec, assets, priors)
        assert list(menu.pub.key) == row['key'] == parent['key']
        tests = model.public_menus(rec, priors, assets)
        # Preserve the historical public anchor. Do not use another rotation's
        # evaluation-policy choices as training inputs.
        anchor = tuple(row['q'])
        frames = {}
        for role, h in [('fit',(k-1)%3), ('evaluate',(k+1)%3)]:
            paired = model.owner.paired_priors(menu, heads[h][0])
            frames[role] = nominate(tests, channels[h], paired, menu, anchor)
        j = run.engine.random_index(menu.pub.key, 'terminal-source-router-assigned-v1', len(frames['fit']))
        schedule.append(dict(key=row['key'], rotation=k, j=j, **frames))
    return schedule


def action(rec, row, arm, h, priors, assets, heads, channels, parent_channels):
    q = tuple(arm['q'])
    menu = routing.search.FrameMenu(rec, assets, priors)
    opt, previous, _, _ = model.owner.evaluate_at(menu, q, heads[h], parent_channels[h])
    before = run.route.run_action(rec, row, opt, previous, assets)
    counts = {a:np.array(before['counts'][a], dtype=int) for a in run.ARMS}
    start = counts['candidate'].copy()
    for a in ARMS[len(run.ARMS):]:
        origin = ('rules_on_independent' if a=='independent_joint_veto' else
                  'trippy_mpnet' if a=='trippy_joint_veto' else 'candidate')
        counts[a] = counts[origin].copy()
    flags = Counter()
    traces = []
    v, gold = old.single_cell(rec, q)
    if arm['i'] is not None:
        tests = model.public_menus(rec, priors, assets, [q])
        i = arm['i']
        t = next(t for t in tests[q] if t.i == i)
        paired = model.owner.paired_priors(menu, heads[h][0])
        fitted = model.estimates({q:[t]}, channels[h])[q,i]
        original = np.asarray(priors[menu.pub.key,i]['p'])
        probe, joint, summary = model.decision(t, paired[i], original, fitted)
        direct, _, _ = model.decision(t, paired[i], original, fitted, 'direct')
        assert abs(estimated_gain(arm)-estimated_gain(summary)) < 1e-10
        union = lambda b: dict(previous) | {i:model.combine(previous.get(i), b)}
        merged = union(probe)
        simple = union(direct)
        decode = job.verifier.direct_decoder(rec, q, assets)
        alpha = assets[5].get(q[1], {()})
        inc = t.ids[t.inc]
        for value in sorted(alpha | {v}):
            bit = t.predicate.column(value)
            if i in previous and previous[i].delta[previous[i].field.column(value)] > .25:
                continue
            if max(probe.delta[bit], direct.delta[bit]) <= .25:
                continue
            initial = decode(value, previous)
            def score(plan):
                return np.asarray(run.prev.audit.count(plan, q, value, gold)[0], dtype=int)
            base = initial['candidate']
            support = [value==v, value in alpha]
            def add(which, updated, earlier):
                counts[which] += np.outer(support, updated - earlier)
            base_score = score(base)
            if direct.delta[bit] > .25 and base[1][i] == inc:
                proposed = decode(value, simple)['candidate']
                if proposed[1][i] == direct.predicted[bit]:
                    add('direct_channel', score(proposed), base_score)
            if probe.delta[bit] <= .25:
                continue
            moved = decode(value, merged)
            marginal = moved['candidate']
            can_move = base[1][i] == inc and marginal[1][i] == probe.predicted[bit]
            if not can_move:
                marginal = base
            selected = model.choose_closed(joint[bit],t,q,value,base,marginal)
            selected_score, marginal_score = score(selected), score(marginal)
            add('candidate', selected_score, base_score)
            add('without_joint_veto', marginal_score, base_score)
            add('coordinate_oracle', np.maximum(base_score,marginal_score), base_score)
            flags['licensed_returns'] += 1
            flags['material_changes'] += int(marginal[1][i] != base[1][i])
            flags['vetoed_source_moves'] += int(selected[1][i] != marginal[1][i])
            controls = {}
            for name, extra in [('trippy_mpnet','trippy_joint_veto'),
                                ('rules_on_independent','independent_joint_veto')]:
                prev_plan = initial[name]
                if name == 'trippy_mpnet':
                    # Give the identical MAP at i only; preserve all unrelated predictions.
                    refs = list(prev_plan[1])
                    refs[i] = int(probe.predicted[bit])
                    proposal = prev_plan[0], refs
                else:
                    proposal = moved[name]
                add(name, score(proposal), score(prev_plan))
                guarded = model.choose_closed(joint[bit],t,q,value,prev_plan,proposal)
                add(extra, score(guarded), score(prev_plan))
                controls[name] = int(proposal[1][i])
            if v == value:
                traces.append(dict(i=i,q=q,bit=bit,source=int(gold[1][i]),start=int(base[1][i]),
                    marginal=int(marginal[1][i]),selected=int(selected[1][i]),controls=controls))
    assert np.array_equal(start, counts['parent_at_read'])
    return dict(n=before['n'], q=q, counts={a:c.tolist() for a,c in counts.items()},
                flags=dict(flags), traces=traces), gold[1]


def fit_routers(records, parents, schedule, priors, assets, heads, channels, parent_channels):
    samples = defaultdict(list)
    logs = []
    for rec, row, s in zip(records, parents, schedule, strict=True):
        arms = s['fit']
        if len(arms)==1:
            continue
        k, j = s['rotation'], s['j']
        out, gold = action(rec,row,arms[j],(k-1)%3,priors,assets,heads,channels,parent_channels)
        key = tuple(row['key'])
        center = sum(bool(y) and priors[key,i]['start']==y for i,y in enumerate(gold))
        c = out['counts']['candidate']
        rewards = (c[0][1]-center, Fraction(c[1][1],out['n'])-center)
        for b, value in zip(job.BRANCHES,rewards,strict=True):
            target = (2 if j else -2)*(float(value)-arms[j][b+'_gain'])
            samples[k,b].append((job.features(arms,b),target))
        logs.append(dict(key=key, rotation=k, q=out['q'], j=j, n=out['n'], center=center,
                         counts=c, rewards=list(map(str,rewards))))
    routers = {}
    for k in range(3):
        for b in job.BRANCHES:
            logs_k = samples[(k+2)%3,b]
            if logs_k:
                x,y = zip(*logs_k,strict=True)
                vec = DictVectorizer()
                reg = Ridge(alpha=3,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
                routers[k,b] = vec,reg
    choices = []
    for s in schedule:
        k = s['rotation']
        arms = s['evaluate']
        gains = []
        if len(arms)>1 and (k,'clean') in routers:
            for b in job.BRANCHES:
                vec, reg = routers[k,b]
                offset = arms[1][b+'_gain'] - arms[0][b+'_gain']
                gains.append(float(offset+reg.predict(vec.transform([job.features(arms,b)]))[0]))
        g = .75*gains[0]+.25*gains[1] if gains else None
        choices.append(dict(key=s['key'], gains=gains, chosen=int(g is not None and g>.30)))
    return routers, choices, logs


def score(records, parents, schedule, choices, args):
    units, rows = [], []
    matrices = defaultdict(list)
    for rec,row,s,c in zip(records,parents,schedule,choices,strict=True):
        assert row['key']==s['key']==c['key']
        units.append(dict(key=[(row['key'][0],)],endpoints=row['endpoints']))
        options = [action(rec,row,a,(s['rotation']+1)%3,*args)[0] for a in s['evaluate']]
        for which,j in [('primary',c['chosen']),('forced',len(options)-1)]:
            out = options[j]
            matrices[which].append([run.engine.point(out['counts'][a],out['n']) for a in ARMS])
        rows.append(dict(key=row['key'],labels=row['endpoints'],chosen=c['chosen'],options=options))
    atomic_json(ROOT/'rows.json',rows)
    rule = dict(metrics=['state','copy_source'],controls=list(ARMS[1:]))
    panels = {k:run.prev.audit.stats.comparisons(units,np.asarray(x,dtype=float),rule,FAMILY)
              for k,x in matrices.items()}
    atomic_json(ROOT/'scores.json',dict(family=FAMILY,rows=sha(ROOT/'rows.json'),panels=panels))


def save_heads(name, heads):
    with atomic_binary(ROOT/name,replace=False) as out:
        joblib.dump(heads,out,compress=3)


def main(args):
    priors,assets,parents,heads = routing.inputs(args)
    prev_lock = run.prev.read(old.ROOT/'choices.json')
    assert sha(old.ROOT/'channels.joblib')==prev_lock['receipts']['channels.joblib']
    parent_channels = joblib.load(old.ROOT/'channels.joblib')
    records = list(run.records_for_fit(args))
    assert len(records)==len(parents)==4129
    protocol = dict(code=sha(__file__), model=sha(model.__file__), inputs=sha(args.inputs),
        parent=sha(old.ROOT/'choices.json'), family=FAMILY, population='Original rank_fit 626 dialogues only',
        thresholds=dict(state=.02,source=.25,route=.30,replacement=.25,paired_draws=500000),
        channel='One uniformly assigned legal address per fitting frame. Model A=terminal public predicate, '
                'B=returned public predicate and the reference ID S. Fit P(A|S,x) and P(B|A,S,x). '
                'Predict with the original reference prior and 25% uniform corruption. The best source for '
                'one test per purchased address is licensed by the unchanged margins. Preserve previous '
                'licensed branches. Choose the feasible keep or move plan with greatest joint mass for '
                'its implied terminal predicate and reference, keeping on a tie.',
        route='Dialogue-disjoint source/route/evaluation roles k+1/k+2/k. Two prospective addresses, '
              'one randomized for router fitting. Targets are true and replacement mean net sources actually '
              'corrected by the complete decoder. Forced alternative is a separate diagnostic.',
        attribution='All arms same start access and address. Direct emission and no joint veto ablations. '
                    'Both matched baselines additionally get their own keep/move joint-score veto in controls. '
                    'Oracle bound is per-response coordinate-wise keep/move with privileged labels for diagnosis.')
    if not (ROOT/'protocol.json').exists():
        atomic_json(ROOT/'protocol.json',protocol)
    assert run.prev.read(ROOT/'protocol.json')==protocol
    source = source_schedule(records,parents)
    if not (ROOT/'source-schedule.json').exists():
        atomic_json(ROOT/'source-schedule.json',source)
    if not (ROOT/'channels.joblib').exists():
        channels, stats = fit_channels(records,parents,source,priors,assets)
        save_heads('channels.joblib',channels)
        atomic_json(ROOT/'source-counts.json',stats)
    channels = joblib.load(ROOT/'channels.joblib')
    print('Source heads ready.',flush=True)
    if not (ROOT/'schedule.json').exists():
        schedule = schedule_fields(records,parents,priors,assets,heads,channels,prev_lock['choices'])
        atomic_json(ROOT/'schedule.json',schedule)
    schedule = run.prev.read(ROOT/'schedule.json')
    print('Public address and reference forecasts frozen.',flush=True)
    shared = priors,assets,heads,channels,parent_channels
    if not (ROOT/'choices.json').exists():
        routers, choices, logs = fit_routers(records,parents,schedule,*shared)
        save_heads('routers.joblib',routers)
        atomic_json(ROOT/'rewards.json',logs)
        files = ['protocol.json','source-schedule.json','source-counts.json','channels.joblib',
                 'schedule.json','routers.joblib','rewards.json']
        atomic_json(ROOT/'choices.json',dict(choices=choices,receipts={p:sha(ROOT/p) for p in files}))
    lock = run.prev.read(ROOT/'choices.json')
    assert all(sha(ROOT/f)==digest for f,digest in lock['receipts'].items())
    print('All policies frozen before comparative scoring.',flush=True)
    score(records,parents,schedule,lock['choices'],shared)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
