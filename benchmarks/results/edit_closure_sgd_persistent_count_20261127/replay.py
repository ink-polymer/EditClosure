"""Evaluate persistent slot ownership on the same decoder and one-read budget."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_persistent_count as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_terminal_probability_20261127 import replay as terminal
from experiments.io import atomic_json, sha


ORIG, AUDIT, BASE = terminal.ORIG, terminal.AUDIT, terminal.BASE
SCENARIOS = tuple(terminal.route.unread.SCENARIOS)
DECODERS = ('user_fill', 'user_cross_unit', 'user_overwrite', 'all_overwrite')
ROUTES = ('veto_structure', 'veto_grouped', 'conditioned_bound')
METHODS = (*DECODERS, *ROUTES)
LOCKED = 'training_selected'


def public(d, old, raw, f, learned, grouped, modes):
    turn = old['key'][2]
    states = state_grid(tuple(map(len, d.domains)))
    bindings, mentions = policy.trace(d, turn)
    edits = policy.edits(d, turn, bindings, mentions)
    tables = [np.asarray(v) for v in old['tables']]
    supports = [np.asarray(v, dtype=bool) for v in old['supports']]
    q = old['anchors'][BASE]
    protected = ORIG.previous.cue(raw, 'preference') | ORIG.previous.cue(raw, 'carrier')
    decoded = {}
    for read, original in enumerate(tables):
        slot, stamp = old['history'][read]
        if stamp>turn or len(original)!=len(supports[read]) or len(original)!=len(d.domains[slot])-2:
            raise ValueError('A response would change a one-read address or its alphabet')
        decoded[read] = {BASE: original.tolist()}
        for name, writes in edits.items():
            updated = policy.earlier.apply(original, states, slot, protected, writes)
            changed = states[updated]!=states[original]
            if changed[:, slot].any() or np.any(changed.sum(axis=1)>1):
                raise ValueError('The decoder changed its paid slot or did more than one closed write')
            decoded[read][name] = updated.tolist()
    explicit = {i: c for i, c in bindings.items() if c.source!='accepted_recap'}
    retention = [policy.preserves(t, states, h, explicit) for t, h in zip(tables, supports, strict=True)]
    valid = np.asarray([retention[q]<=kept for kept in retention])
    choices = {}
    for name, packet, mode in zip(ROUTES[:2], (learned, grouped), modes, strict=True):
        index = packet['choices'].get(mode, q)
        choices[name] = index if valid[index] else q
    conditional = q
    if explicit:
        emitted = states[f['states']]
        eligible = np.all([emitted[:, i]==c.value for i, c in explicit.items()], axis=0)
        if eligible.any():
            prior = np.asarray(learned['p']['typed'])
            mass = np.r_[prior[:-1]*eligible, prior[-1]]
            mass /= mass.sum()
            lower = np.asarray(f['lower'])
            expected = lower@mass
            danger = (lower<0.)@mass
            value = np.where(valid & (danger<=terminal.HARM_LIMIT), expected, -np.inf)
            selected = int(value.argmax())
            if value[selected]>terminal.route.MARGIN:
                conditional = selected
    choices['conditioned_bound'] = conditional
    return {'decoded': decoded, 'commitments': {i: asdict(c) for i, c in bindings.items()},
            'choices': choices, 'protected': [sorted(v) for v in retention]}


def collect(data, manifest, archives, modes):
    dialogs, _, native = AUDIT.RANK.read_split(data)
    if native!=manifest:
        raise ValueError('The original SGD release changed')
    names = {(d.cluster, d.service): d for d in dialogs}
    sources = [ORIG.indexed(p) for p in archives[1:]]
    rows = []
    for old in archives[0]:
        key = tuple(old['key'])
        raw, feat, learned, grouped = (p.pop(key) for p in sources)
        turn = key[2]
        d = names[key[:2]]
        if (old['history'], old['anchors'], old['payoff'])!=(feat['paid'], feat['anchors'], feat['labelled_payoffs']):
            raise ValueError('A terminal-calibration trace uses different histories or reference scores')
        if old['payoff']!=learned['payoff'] or old['payoff']!=grouped['payoff']:
            raise ValueError('The input routing comparisons used different decoded states')
        safe = ORIG.SCAN.shared.masked(d, turn)
        compile_plan = public(safe, old, raw, feat, learned, grouped, modes)
        if len(rows)<3:
            hidden = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call)) for t in d.turns))
            if compile_plan != public(ORIG.SCAN.shared.masked(hidden, turn), old, raw, feat, learned, grouped, modes):
                raise ValueError('An ownership rule used future or private observations')

        target = int(np.ravel_multi_index(d.turns[turn].reference, tuple(map(len, d.domains))))
        reads = [d.domains[i].index(d.turns[stamp].earlier_call[d.slots[i]])-2 for i, stamp in old['history']]
        if target!=old['target'] or reads!=old['received']:
            raise ValueError('The native ground truth or legal receipts changed')
        payloads = {m: [ORIG.score(t[m], target, reads[q]) for q, t in compile_plan['decoded'].items()] for m in (BASE, *DECODERS)}
        if payloads[BASE]!=old['payoff']:
            raise ValueError('A response from the frozen reference was changed')
        grid = state_grid(tuple(map(len, d.domains)))
        witnesses = {i: dict(c, exact=bool(grid[target, i]==c['value'])) for i, c in compile_plan['commitments'].items()}
        rows.append({**compile_plan, 'key': list(key), 'history': old['history'], 'anchors': old['anchors'], 'target': target,
                     'confirmed': witnesses, 'reads': reads, 'measurements': payloads})
    if any(sources):
        raise ValueError('The original frame set changed')
    return rows


def score(rows, m, s, anchor=BASE):
    decoder = m if m in DECODERS else BASE
    plans = [r['measurements'][decoder][r['choices'][m] if m in ROUTES else r['anchors'][anchor]] for r in rows]
    return ORIG.expect(np.asarray(plans), s)


def effects(rows):
    before, clean = (score(rows, BASE, s) for s in ('iid25', 'clean'))
    return {m: {'gain_pp': float(100*(score(rows, m, 'iid25')-before).mean()),
                'repairs': int(np.count_nonzero(score(rows, m, 'clean')>clean)),
                'regressions': int(np.count_nonzero(score(rows, m, 'clean')<clean))} for m in METHODS}


def train_screen(rows, splitting):
    folds = []
    for f in splitting['folds']:
        sample = [r for r in rows if r['key'][1] in f['services']]
        if len(sample)!=f['original_frames']:
            raise ValueError('The original training service folds changed')
        folds.append({'services': f['services'], 'effects': effects(sample)})
    current = effects(rows)
    eligible = [m for m, effect in current.items() if effect['gain_pp']>ORIG.EPS and not effect['regressions']
                and all(f['effects'][m]['gain_pp']>=-ORIG.EPS for f in folds)]
    best = max(eligible, key=lambda m: current[m]['gain_pp'], default=BASE)
    return {'mode': best, 'eligible': eligible, 'effects': current, 'folds': folds}


def compare(rows, mode, family):
    cases = [(s, m, BASE, BASE) for s in SCENARIOS for m in METHODS]
    cases.extend((s, LOCKED, BASE, b) for s in SCENARIOS for b in (BASE, *ORIG.PEERS))
    def values(arm, scenario, anchor=BASE):
        return score(rows, mode if arm==LOCKED else arm, scenario, anchor)
    differences = np.column_stack([values(m, s)-values(mode if m==LOCKED and mode in DECODERS else v, s, b)
                                   for s, m, v, b in cases])
    if mode in DECODERS:
        # The locked method's own previous address remains a separate ablation.
        for i, (s, m, _, b) in enumerate(cases):
            if m==LOCKED and b==BASE:
                differences[:, i] = values(m, s)-values(BASE, s)
    differences[np.abs(differences)<ORIG.EPS] = 0.
    limits, n = AUDIT.REPLAY.archive.intervals(rows, differences, family)
    claims = [c for r in rows for c in r['confirmed'].values()]
    return {'frames': len(rows), 'dialogues': n, 'effects': effects(rows), 'witnesses': len(claims),
            'correct_witnesses': sum(c['exact'] for c in claims),
            'paired_pp': {'/'.join((s, m, b)): ci.tolist() for (s, m, _, b), ci in zip(cases, limits, strict=True)},
            'iid25_accuracy_pct': {m: float(100*values(m, 'iid25').mean()) for m in (BASE, *METHODS, LOCKED)}}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'original', 'interval', 'probability', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--preceding', type=Path)
    args = parser.parse_args()
    origin, route, previous = (getattr(args, m).resolve() for m in ('original', 'interval', 'probability'))
    read = AUDIT.read
    original_lock = read(origin/'freeze.json')
    origin_dev, route_dev = (read(p/'summary.json') for p in (origin, route))
    route_lock = read(route/'freeze.json')
    proba_lock = read(previous/'run/freeze.json')
    grouped = read(previous/'grouped/freeze.json')
    probability_dev = read(previous/'run/summary.json')
    group_dev = read(previous/'grouped/summary.json')
    scenarios = read(previous/'envelope/development.json')
    if (sha(route/'freeze.json'), sha(previous/'run/freeze.json'), sha(previous/'grouped/freeze.json'))!=(
            proba_lock['interval_lock'], grouped['base'], group_dev['freeze']):
        raise ValueError('The earlier training and evaluation routes changed')
    family_parent = scenarios['family']
    if args.preceding is not None:
        preceding = args.preceding.resolve()
        prior = read(preceding/'summary.json')
        if prior['freeze']!=sha(preceding/'freeze.json') or prior['family']<family_parent:
            raise ValueError('The previous development comparison family changed')
        family_parent = prior['family']
    args.output.mkdir()
    modes = (proba_lock['selected'], grouped['selected'])
    load = terminal.route.unread.verify.load

    def run(part, native, release, hashes):
        paths = (route/f'{part}.jsonl.gz', origin/f'{part}.jsonl.gz', previous/f'run/{part}-features.jsonl.gz',
                 previous/f'run/{part}-predictions.jsonl.gz', previous/f'grouped/{part}-predictions.jsonl.gz')
        if tuple(sha(p) for p in paths)!=hashes:
            raise ValueError('The stored public features, probability predictions or native traces changed')
        return collect(args.data/native, release, [load(p) for p in paths], modes)

    cut = read(AUDIT.INPUTS['calibrated'])
    training = run('training', 'train', original_lock['dataset'], (route_lock['training'], original_lock['training'],
                    proba_lock['features'], proba_lock['training_predictions'], grouped['training']))
    screen = train_screen(training, cut)
    raw = args.output/'training.jsonl.gz'
    ORIG.dump(raw, training)
    freeze = args.output/'freeze.json'
    atomic_json(freeze, {**screen, 'source': sha(__file__), 'policy': sha(policy.__file__), 'training': sha(raw),
                         'route': sha(route/'freeze.json'), 'fitted_modes': modes, 'one_read': 1})
    print('Training selection', screen['mode'], screen['effects'], flush=True)
    dev = run('development', 'dev', origin_dev['dataset'], (route_dev['development'], origin_dev['development'],
              probability_dev['features'], probability_dev['predictions'], group_dev['predictions']))
    file = args.output/'development.jsonl.gz'
    ORIG.dump(file, dev)
    seen = set(cut['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    if [len(view) for view in views.values()] != [758, 413, 345]:
        raise ValueError('The original development views changed')
    family = family_parent+len(views)*len(SCENARIOS)*(len(METHODS)+1+len(ORIG.PEERS))
    atomic_json(args.output/'summary.json', {'scope': 'archived_development', 'dev': sha(file), 'freeze': sha(freeze),
                      'family': family, 'groups': {m: compare(rows, screen['mode'], family) for m, rows in views.items()}})


if __name__=='__main__':
    main()
