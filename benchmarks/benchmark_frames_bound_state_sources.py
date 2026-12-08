"""Can a live paid slot and a second bound state slot identify a switch reference?"""
from collections import Counter, defaultdict
from fractions import Fraction
import json

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.io import atomic_json, sha
from . import benchmark_frames_source_objective_routes as previous
from . import edit_closure_frames_snapshot_origin as origins

obs, ex, base, run, trial = previous.obs, previous.ex, previous.base, previous.run, previous.trial
ROOT = previous.ROOT / 'bound-state-sources'
FAMILY = previous.FAMILY + 128
CONTROLS = {'candidate': 'candidate', 'independent_own_accept': 'rules_on_independent',
            'trippy_own_accept': 'trippy_mpnet'}
ARMS = ['candidate', 'fixed_plan', 'independent_own_accept', 'trippy_own_accept', 'previous_candidate']


def save(name, value):
    p = ROOT / name
    if p.exists():
        assert trial.read(p) == json.loads(json.dumps(value, allow_nan=False))
    else:
        atomic_json(p, value)


def same_snapshot(left, right, slot, ledger, cutoff):
    if not left or not right:
        return False
    if left == right:
        return True
    event = ledger.at(left, slot, cutoff)
    return event is not None and event == ledger.at(right, slot, cutoff)


def support(plan, q, value, frames, ledger, cutoff, menu):
    """Owners consistent with the paid binding and another live state binding."""
    address_owner, field = q
    paid = plan.get(field)
    if not paid or not value or not same_snapshot(paid.frame, address_owner, field, ledger, cutoff):
        return {}
    if paid.frame != address_owner and paid.value != value:
        return {}
    result = {}
    for owner in frames:
        if not same_snapshot(address_owner, owner, field, ledger, cutoff):
            continue
        companions = [s for s, c in plan.items() if s != field and c.frame and c.value
                      and (owner, s) in menu and same_snapshot(owner, c.frame, s, ledger, cutoff)]
        if companions:
            result[owner] = sorted(companions)
    return result


def admitted(src, original, allowed, clean, noise):
    """Use one binary confirmation, retaining the original pre- and post-read margins."""
    ids = src['ids']
    priors = np.asarray(src['priors'])
    likelihood = .75 * np.asarray(clean) + .25 * noise
    posterior = priors[-1] * likelihood
    posterior /= posterior.sum()
    t = int(posterior.argmax())
    c = ids.index(original)
    ok = (ids[t] in allowed and original == src['start'] and clean[t] > clean[c]
          and (priors[:, t] - priors[:, c]).max() <= .25
          and posterior[t] - posterior[c] > .25)
    return ids[t] if ok else original


def conditional_rows(src):
    rows = []
    for owner in src['ids']:
        sizes = [len(bindings.get(str(owner), ())) for bindings in src['supports'].values()]
        rows.append({'field=' + src['q'][1]: 1, 'address_owner': owner == src['q'][0],
                     'null': owner == 0, 'owner_present': owner in src['connected'],
                     'snapshot_witness': src['written'], 'supported_arms': sum(n > 0 for n in sizes),
                     'companions': max(sizes), 'cue_match': bool(src['cue']) and owner in src['connected'],
                     'paid_with_companion': owner == src['q'][0] and any(sizes),
                     'panel_size': len(src['ids']), 'switches': src['count']})
    return rows


def extract(args, picks, rows):
    records, parents, shared, _, menus, xs = ex.load(args)
    fitted = joblib.load(ex.ROOT / 'heads.joblib')
    fitted = (*fitted[:2], joblib.load(obs.ROOT / 'weights.joblib'), fitted[3])
    pre = joblib.load(run.ROOT / 'request-heads.joblib')
    designs, observations = [], []
    for rec, parent, pick, row, m, x in zip(records, parents, picks, rows, menus, xs, strict=True):
        masked = base.run.study.design.public_record(rec)
        pub, history, target = masked[0].original[0]
        assert history is target is None and list(pub.key) == parent['key'] == pick['key'] == row['key']
        q = tuple(pick['q'][pick['chosen']])
        ix = [i for i, ref in enumerate(pub.links) if ref.action == 'switch_frame']
        if not ix:
            continue
        ledger = origins.Ledger(pub, masked[3])
        cutoff = pub.key[1] - 1
        event = ledger.at(*q, cutoff)
        v = event.value if event else pub.bank.get(q[0], {}).get(q[1], ())
        if not v:
            continue
        h = (parent['rotation'] + 1) % 3
        pair = trial.pair_priors(masked, h, shared)
        features = x or run.model.utterance_rows(pub, masked[3][0], shared[0])
        ctx = base.p.routing.search.FrameMenu(masked, shared[1], shared[0])
        _, probes, _, _ = base.prep.prev.channel.base.owner.evaluate_at(ctx, q, shared[2][h], shared[-1][h])
        decode = base.p.job.verifier.direct_decoder(masked, q, shared[1])
        native = decode(v, probes)
        plans = {a: native[k] for a,k in CONTROLS.items()}
        veto = {i for i,b in probes.items() if b.delta[b.field.column(v)] > .25}
        if q in m:
            actions, _ = ex.options(masked, {q: m[q]}, x, q, h, shared, fitted, pre)
            t, b = actions[q][1]
            if b.delta[b.field.column(v)] > .25 and t.i not in veto:
                tentative = decode(v, {**probes, t.i: b})
                common = ex.prior.shared_gate.revise(native, tentative, t.i, t.incumbent, t.target)
                plans = {'candidate': common['candidate'], **obs.audit.separate(native, tentative, t)}
                veto.add(t.i)
        menu = set(pub.menu)
        connected = [f for f in pub.frames if same_snapshot(f, q[0], q[1], ledger, cutoff)]
        all_support = {a: {str(k): z for k,z in support(plan, q, v, pub.frames, ledger, cutoff, menu).items()}
                       for a,(plan, _) in plans.items()}
        alpha = shared[1][5].get(q[1], {()})
        assert len(alpha) == row['n']
        for i in ix:
            info = shared[0][pub.key, i]
            vec, w = pre[h]
            p = run.model.tilt(pair[i], vec.transform(features[i]) @ w)
            designs.append(dict(key=list(pub.key), i=i, q=list(q), value=list(v), start=int(info['start']),
                ids=list(info['ids']), count=len(ix), rotation=parent['rotation'], connected=connected,
                written=bool(event), cue=bool(set(v) & set(pub.links[i].cues.get(q[1], ()))),
                priors=[list(info['p']), list(pair[i]), list(p)], supports=all_support, veto=i in veto,
                native={a:int(plan[1][i]) for a,plan in plans.items()}, uniform=int(v in alpha), n=len(alpha)))
        # Only after building all choices from the masked frame expose this one cell to the scorer.
        actual, (_, ys) = base.p.old.single_cell(rec, q)
        observations.extend(dict(key=list(pub.key), i=i, y=int(ys[i]), hit=v == actual) for i in ix)
    save('public.json', designs)
    save('observations.json', observations)


def fit(designs, observations):
    groups = defaultdict(list)
    for src, obs_row in zip(designs, observations, strict=True):
        assert src['key'] == obs_row['key'] and src['i'] == obs_row['i']
        features = conditional_rows(src)[src['ids'].index(obs_row['y'])]
        groups[src['rotation']].append((features, obs_row['hit'], 1 / src['count'], src['key'][0]))
    models = {}
    for k, samples in groups.items():
        x, y, weights, _ = zip(*samples, strict=True)
        vec = DictVectorizer()
        clf = LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=737)
        clf.fit(vec.fit_transform(x), y, sample_weight=weights)
        models[k] = vec, clf
    frozen = []
    for src in designs:
        k = (src['rotation'] + 1) % 3
        assert all(d != src['key'][0] for _,_,_,d in groups[k])
        vec, clf = models[k]
        w = clf.predict_proba(vec.transform(conditional_rows(src)))[:,1]
        preds = {}
        for a, incumbent in src['native'].items():
            allowed = [int(t) for t in src['supports'][a]]
            preds[a] = incumbent if src['veto'] else admitted(src, incumbent, allowed, w, src['uniform']/src['n'])
        frozen.append(dict(key=src['key'], i=src['i'], clean=w.tolist(), preds=preds))
    save('policy.json', dict(rows=frozen, public=sha(ROOT/'public.json'), folds={str(k):len(v) for k,v in groups.items()}))


def main(args):
    path = previous.ROOT
    root_scores = trial.read(path/'scores.json')
    assert all(root_scores[key] == sha(path/file) for key,file in [('rows','rows.json'), ('choices','choices.json')])
    save('protocol.json', dict(code=sha(__file__), inputs=sha(args.inputs), upstream=sha(path/'scores.json'),
        family=FAMILY, scope='rank_fit only, original MPNet and final registered address. Use publicly '
        'known expected value at the paid address. A switch reference can change only after this value '
        'is confirmed and its decoder already binds the paid field and at least one other nonempty slot '
        'to that historical owner or exactly the same recorded write. Share the fitted binary response '
        'channel and original priors across all arms; each chooses using its own state. Guard source .25 '
        'before and after, preserve existing licensed updates and .02/.30 native state/address. One '
        'address, .25 uniform. Head trained in a distinct dialogue rotation. All other responses unchanged. '
        'Oracle diagnostics relax confidence and may abstain, keeping baseline predictions fixed.'))
    parents = trial.read(path/'rows.json')
    if not (ROOT/'observations.json').exists():
        extract(args, trial.read(path/'choices.json')['rows'], parents)
    designs, labels = trial.read(ROOT/'public.json'), trial.read(ROOT/'observations.json')
    fit(designs, labels)
    frozen = trial.read(ROOT/'policy.json')['rows']
    rows = {tuple(r['key']): dict(key=r['key'],labels=r['labels'],n=r['n'],counts={
        a: np.asarray(r['counts']['candidate' if a=='previous_candidate' else a]).copy() for a in ARMS}) for r in parents}
    diag = Counter()
    oracle = defaultdict(Fraction)
    for src, target, policy in zip(designs, labels, frozen, strict=True):
        assert src['key']==target['key']==policy['key'] and src['i']==target['i']==policy['i']
        row = rows[tuple(src['key'])]
        y = target['y']
        mass = Fraction(3*target['hit'],4) + Fraction(src['uniform'],4*src['n'])
        diag['references'] += 1
        diag['positive_source'] += bool(y)
        diag['factual_match'] += target['hit']
        for a, z in policy['preds'].items():
            old = src['native'][a]
            caps = {int(t) for t in src['supports'][a]}
            diag[a+'/two_fields'] += bool(caps)
            diag[a+'/alternative'] += bool(caps-{old})
            diag[a+'/wrong_correct_available'] += int(bool(y) and old!=y and y in caps)
            diag[a+'/crossing'] += z != old
            delta = int(bool(y) and z==y) - int(bool(y) and old==y)
            row['counts'][a][:,1] += np.array([target['hit'],src['uniform']])*delta
            if target['hit']:
                diag[a+'/factual_repair'] += delta > 0
                diag[a+'/factual_harm'] += delta < 0
            oracle[a] += mass * (bool(y) and old != y and y in caps)
    rows = list(rows.values())
    metrics = {}
    for k,i in [('official',0),('five',2)]:
        def points(r, name):
            c,u = r['counts'][name]
            return [(3*int(c[j])+Fraction(int(u[j]),r['n']))/4 for j in (i,1)]
        tab = run.prev.past.paired.paired(rows, ARMS, points, FAMILY)
        metrics[k]=tab['state']
        metrics['source']=tab['copy_source']
    total = sum(r['labels'] for r in rows)
    assert len(rows)==4129 and total==1868 and len({r['key'][0] for r in rows})==626
    save('scores.json', dict(policy=sha(ROOT/'policy.json'), observations=sha(ROOT/'observations.json'),
        parent=sha(path/'rows.json'), protocol=sha(ROOT/'protocol.json'), metrics=metrics, counts=diag,
        oracle_gain_over_own_pp={a:100*float(g/total) for a,g in oracle.items()},
        ceiling_scope='Fixed current address, confirmation category and two live bindings. Oracle may ignore '
        'all confidence gates, and perfectly change any wrong source reachable in the decoder own set.'))
    print(dict(diag), {a:float(v) for a,v in oracle.items()}, flush=True)


if __name__ == '__main__':
    main(base.prep.prev.prev.parser().parse_args())
