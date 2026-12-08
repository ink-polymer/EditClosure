"""Compare slot-local revision policies with the preceding fixed SGD decoder."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_count_revisions as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_persistent_count_20261127 import replay as before
from experiments.io import atomic_json, sha


ORIG, AUDIT, ANCHOR = before.ORIG, before.AUDIT, before.BASE
BASE = 'user_fill'
ARMS = ('expanded_fill', 'expanded_cross_unit', 'scoped_cross_unit', 'confirmed_overwrite', 'scoped_overwrite')
METHODS = (BASE, 'user_cross_unit', *ARMS)
LOCKED = 'training_selected'
load = before.terminal.route.unread.verify.load


def compile_public(d, old, original):
    turn = old['key'][2]
    states = state_grid(tuple(map(len, d.domains)))
    direct, active, confirmed, mentions, released = policy.trace(d, turn)
    edits = policy.updates(d, turn, direct, active, confirmed, mentions)
    protected = ORIG.previous.cue(original, 'carrier') | ORIG.previous.cue(original, 'preference')
    all_tables = {}
    for q, (slot, stamp) in enumerate(old['history']):
        raw = old['decoded'][str(q)]
        table = np.asarray(raw[ANCHOR])
        if stamp>turn or len(table)!=len(d.domains[slot])-2:
            raise ValueError('A closed edit changed the legal one-read alphabet')
        plans = {m: raw[m] for m in (BASE, 'user_cross_unit')}
        for method, proposed in edits.items():
            answer = policy.earlier.apply(table, states, slot, protected, proposed)
            diff = states[answer]!=states[table]
            if np.any(diff[:, slot]) or np.any(diff.sum(axis=1)>1):
                raise ValueError('A rule changed more than one unread slot')
            plans[method] = answer.tolist()
        all_tables[q] = plans
    return {'tables': all_tables, 'released': released, 'claims': [{i: asdict(c) for i, c in x.items()}
                                                                  for x in (direct, active, confirmed)]}


def run(data, release, originals, previous):
    raw, _, identity = AUDIT.RANK.read_split(data)
    if identity!=release:
        raise ValueError('The training or development source replaced its original release')
    units = {(d.cluster, d.service): d for d in raw}
    book = ORIG.indexed(originals)
    results = []
    for prior in previous:
        key = tuple(prior['key'])
        native = units[key[:2]]
        old = book.pop(key)
        if old['history']!=prior['history'] or old['anchors']!=prior['anchors']:
            raise ValueError('A comparison changed the legal reads')
        visible = ORIG.SCAN.shared.masked(native, key[2])
        public = compile_public(visible, prior, old)
        if len(results)<3:
            replay = replace(native, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                                 for t in native.turns))
            if public!=compile_public(ORIG.SCAN.shared.masked(replay, key[2]), prior, old):
                raise ValueError('The revision parser accessed a labelled or hidden value')
        label = int(np.ravel_multi_index(native.turns[key[2]].reference, tuple(map(len, native.domains))))
        readings = [native.domains[i].index(native.turns[t].earlier_call[native.slots[i]])-2 for i, t in prior['history']]
        if label!=prior['target'] or readings!=prior['reads']:
            raise ValueError('The rebuilt labels or historical responses changed')
        payoff = {m: [ORIG.score(t[m], label, readings[i]) for i, t in public['tables'].items()] for m in METHODS}
        if any(payoff[m]!=prior['measurements'][m] for m in (BASE, 'user_cross_unit')):
            raise ValueError('A frozen reference method does not reproduce')
        state = native.turns[key[2]].reference
        proof = [[[i, c['value'], c['turn'], c['source'], state[i]==c['value']] for i, c in claims.items()] for claims in public['claims']]
        results.append({**public, 'key': list(key), 'anchors': prior['anchors'], 'history': prior['history'], 'label': label,
                        'readings': readings, 'score': payoff, 'claim_scores': proof})
    if book:
        raise ValueError('Some original training or development frames were omitted')
    return results


def scores(rows, variant, noise, address=ANCHOR):
    return ORIG.expect(np.asarray([r['score'][variant][r['anchors'][address]] for r in rows]), noise)


def measure(rows):
    original = scores(rows, BASE, 'iid25')
    clean = scores(rows, BASE, 'clean')
    results = {}
    for method in METHODS[1:]:
        difference = scores(rows, method, 'iid25')-original
        raw = scores(rows, method, 'clean')-clean
        results[method] = {'gain_pp': float(difference.mean()*100), 'clean_fixes': int(np.sum(raw>0)),
                           'clean_losses': int(np.sum(raw<0))}
    claims = []
    for i in range(3):
        witness = [v[-1] for r in rows for v in r['claim_scores'][i]]
        claims.append({'counts': len(witness), 'correct': sum(witness)})
    return {'effects': results, 'frames': len(rows), 'claims': claims, 'releases': sum(len(r['released']) for r in rows)}


def choose(rows, split):
    cohorts = []
    for fold in split['folds']:
        sample = [r for r in rows if r['key'][1] in fold['services']]
        if len(sample)!=fold['original_frames']:
            raise ValueError('The original held-service training fold changed')
        cohorts.append({'services': fold['services'], **measure(sample)})
    direct = measure(rows)
    accepted = [m for m in ARMS if direct['effects'][m]['gain_pp']>ORIG.EPS and not direct['effects'][m]['clean_losses']
                and all(f['effects'][m]['gain_pp']>=-ORIG.EPS for f in cohorts)]
    return {**direct, 'admitted': accepted, 'folds': cohorts,
            'selected': max(accepted, key=lambda m: direct['effects'][m]['gain_pp'], default=BASE)}


def summarize(rows, selected, family):
    pairs = [(s, m, BASE) for s in before.SCENARIOS for m in METHODS[1:]]
    pairs.extend((s, LOCKED, b) for s in before.SCENARIOS for b in (BASE, *ORIG.PEERS))
    pooled = []
    for s, m, b in pairs:
        arm = selected if m==LOCKED else m
        control = scores(rows, BASE, s) if b==BASE else scores(rows, arm, s, b)
        pooled.append(scores(rows, arm, s)-control)
    matrix = np.column_stack(pooled)
    matrix[np.abs(matrix)<ORIG.EPS] = 0.
    bands, dialogues = AUDIT.REPLAY.archive.intervals(rows, matrix, family)
    return {**measure(rows), 'dialogues': dialogues,
            'iid25_accuracy_pct': {m: float(100*scores(rows, selected if m==LOCKED else m, 'iid25').mean())
                                   for m in (*METHODS, LOCKED)},
            'paired_pp': {'/'.join(p): v.tolist() for p, v in zip(pairs, bands, strict=True)}}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'prior', 'original', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    root, earlier = args.prior.resolve(), args.original.resolve()
    read = AUDIT.read
    lock, dev = (read(root/'final'/name) for name in ('freeze.json', 'summary.json'))
    full, summary = (read(earlier/name) for name in ('freeze.json', 'summary.json'))
    prior_comps = read(root/'matched.json')
    if prior_comps['primary']!=sha(root/'final/summary.json') or dev['freeze']!=sha(root/'final/freeze.json'):
        raise ValueError('The previous training choices or comparison family changed')
    def data(part, split, manifest, original_hash, new_hash):
        a, b = earlier/f'{part}.jsonl.gz', root/'final'/f'{part}.jsonl.gz'
        if (sha(a), sha(b))!=(original_hash, new_hash):
            raise ValueError('An earlier decoded response archive changed')
        return run(args.data/split, manifest, load(a), load(b))
    args.out.mkdir()
    training = data('training', 'train', full['dataset'], full['training'], lock['training'])
    cut = read(AUDIT.INPUTS['calibrated'])
    trained = choose(training, cut)
    train = args.out/'training.jsonl.gz'
    ORIG.dump(train, training)
    freeze = args.out/'freeze.json'
    atomic_json(freeze, {**trained, 'source': sha(__file__), 'policy': sha(policy.__file__), 'training': sha(train),
                         'previous': sha(root/'final/freeze.json'), 'read_budget': 1})
    print('Training-only choice', trained['selected'], trained['effects'], flush=True)
    measured = data('development', 'dev', summary['dataset'], summary['development'], dev['dev'])
    path = args.out/'development.jsonl.gz'
    ORIG.dump(path, measured)
    seen = set(cut['seen_services'])
    groups = {'all': measured, 'seen': [r for r in measured if r['key'][1] in seen],
              'unseen': [r for r in measured if r['key'][1] not in seen]}
    if [len(g) for g in groups.values()]!=[758, 413, 345]:
        raise ValueError('The original development cohorts changed')
    family = prior_comps['family']+len(groups)*len(before.SCENARIOS)*(len(METHODS)+len(ORIG.PEERS))
    atomic_json(args.out/'summary.json', {'scope': 'archived_development', 'family': family, 'freeze': sha(freeze),
                                         'development': sha(path), 'views': {m: summarize(r, trained['selected'], family)
                                                                            for m, r in groups.items()}})


if __name__=='__main__':
    main()
