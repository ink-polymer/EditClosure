"""Screen fixed-read SGD repairs with agreement across public response tables."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_address_support as policy
from experiments.io import atomic_json, sha
from . import sgd_conditional_joint_replay as joint
from .verify_sgd_room_ownership import expected


BASE, FLIGHT, ANCHOR = joint.BASE, joint.FLIGHT, joint.ANCHOR
FRONTIER = FLIGHT.ROOT/'sgd-closure-budget-20261202'
MODES = policy.MODES
CHANNELS = joint.policy.CHANNELS
EPS = 1e-12


def with_support(stream):
    for key, fold, menu, incumbent, addresses, target, actual in stream:
        yield key, fold, menu, incumbent, policy.supports(addresses), target, actual


def fit(bank, branches):
    use = np.repeat(branches, bank.lengths)
    x = bank.x[use]
    lengths, gold, weight = bank.lengths[branches], bank.target[branches], bank.weights[branches]
    local = joint.policy.fit(x[:, :policy.LOCAL_WIDTH], lengths, gold, weight.copy())
    address = joint.policy.fit(x, lengths, gold, weight.copy())
    conditional = policy.fit_conditional(x, lengths, gold, weight)
    return local, address, conditional


def prediction(bank, branches, models):
    use = np.repeat(branches, bank.lengths)
    x, lengths = bank.x[use], bank.lengths[branches]
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    local, address, conditional = models
    return use, (joint.policy.distribution(x[:, :policy.LOCAL_WIDTH], offsets, local)[0],
                 joint.policy.distribution(x, offsets, address)[0],
                 policy.probabilities(x, lengths, conditional))


def out_of_fold(bank):
    result = np.full((3, len(bank.x)), np.nan)
    for fold in range(4):
        held = bank.folds == fold
        use, values = prediction(bank, held, fit(bank, ~held))
        result[:, use] = values
        print('Held training service fold:', fold, 'branches:', int(held.sum()), flush=True)
    if not np.isfinite(result).all():
        raise ValueError('A response did not receive a held-service prediction')
    return result


def select_responses(bank, probability):
    """Resolve the repair for each counterfactual response before any scoring."""
    choices = np.zeros((len(MODES), len(bank.lengths)), dtype=np.int32)
    offsets = bank.offsets
    for group, (a, b) in enumerate(zip(offsets, offsets[1:])):
        features, states = bank.x[a:b], bank.state[a:b]
        for m, values in enumerate(probability):
            choices[m, group] = policy.decision(features, states, values[a:b])
        choices[3, group] = policy.decision(features, states, probability[2][a:b], guarded=True)
    return choices


def measure(bank, choices, reference):
    offsets = bank.offsets
    for r in bank.rows:
        key = tuple(r['key'])
        old = reference.pop(key)
        if old['menu'] != r['history'] or old['picks']['chosen'] != r['incumbent'] or old['fold'] != (
                r['fold'] if r['fold'] >= 0 else None):
            raise ValueError(f'The audited original menu or selector changed at {key}')
        panels = {name: [] for name in (ANCHOR, *MODES)}
        edits = {name: [] for name in MODES}
        for q, (a, b, _, observed) in enumerate(r['windows']):
            gold = bank.target[a:b]
            outcomes = [gold == 0, *(gold == positions for positions in choices[:, a:b])]
            for name, correct in zip(panels, outcomes, strict=True):
                panels[name].append([int(correct[observed]), int(correct.sum()),
                                     int(correct[(observed+1) % len(correct)]), len(correct)])
            if panels[ANCHOR][-1] != old['tables'][q]['payoffs'][0]:
                raise ValueError(f'The original one-read probabilities differ at {key}/{q}')
            for name, positions in zip(MODES, choices[:, a:b], strict=True):
                for offset in np.flatnonzero(positions):
                    group = a+offset
                    new = int(bank.state[offsets[group] + positions[offset]])
                    if new < 0:
                        raise ValueError('Attempt to emit an abstention-only class')
                    edits[name].append([q, int(offset)+2, new])
        yield {'key': key, 'history': r['history'], 'fold': r['fold'], 'picks': old['picks'],
               'payoffs': panels, 'edits': edits}
    if reference:
        raise ValueError('An audited original frame was skipped')


def effects(rows, mode, pick='chosen'):
    repairs = []
    all_regressions = edits = 0
    for row in rows:
        q = row['picks'][pick]
        initial, revised = row['payoffs'][ANCHOR], row['payoffs'][mode]
        repairs.append([expected(revised[q], c)-expected(initial[q], c) for c in CHANNELS])
        all_regressions += sum(y[0] < x[0] for x, y in zip(initial, revised, strict=True))
        edits += len(row['edits'][mode])
    clean = [v[0] for v in repairs]
    return {'frames': len(rows), 'clean_repairs': sum(v > 0 for v in clean),
            'clean_regressions': sum(v < 0 for v in clean), 'all_address_clean_regressions': all_regressions,
            'edited_branches': edits, 'iid25_gain_pp': float(100*sum(v[CHANNELS.index('iid25')] for v in repairs)/len(rows)),
            'delta_pp': {c: float(100*sum(v)/len(rows)) for c, v in zip(CHANNELS, zip(*repairs), strict=True)}}


def checked_frontier(phase):
    report = FLIGHT.READ(FRONTIER/'report.json')
    proof = FLIGHT.READ(FRONTIER/'verification.json')
    trace = FRONTIER/f'{phase}.jsonl.gz'
    if (proof['report'] != sha(FRONTIER/'report.json') or sha(trace) != report['groups_by_split'][phase]['trace']
            or report['frozen_decoder'] != sha(joint.RECENT/'freeze.json')):
        raise ValueError('The prior raw response audit changed')
    return {tuple(row['key']): row for row in BASE.carrier.load(trace)}


def development_source(data, configuration, recap_mode, audited):
    runtime, selection, *_ = configuration
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    if audited.keys() != roster.keys() or assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
        raise ValueError('The old development roster or release changed')
    models = BASE.NATIVE.load_models(data)
    menus = {key: {'history': row['addresses']} for key, row in roster.items()}
    seen = set()
    for frame, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(
            dialogues, menus, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        legal = roster[key]['addresses']
        visible = BASE.NATIVE.witness.shared.previous.masked(d, turn)
        public = replace(prefix, fields=(), reference=())
        facts = joint.candidate_facts(d, visible, turn, legal, configuration, recap_mode)
        q, raw = BASE.REPLAY.parent.response_tables(visible, public, models.request, runtime, legal)
        plan, grid, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
        if plan['history'] != legal:
            raise ValueError(f'The current single-read menu changed at {key}')
        dimensions = tuple(map(len, visible.domains))
        original = [np.ravel_multi_index(t.T, dimensions) for t in raw]
        indices = dict(enumerate(range(len(legal))))
        anchors, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': indices}, turn)
        before = [np.asarray(anchors[i][runtime['unread_mode']]) for i in indices]
        protected = plan['carrier'] | plan['preference']
        chosen, closed = BASE.policy.compose(visible, turn, legal, grid, original, before, protected, q, selection, facts)
        candidates = joint.prepare(visible, public, closed, before, protected, grid)
        gold = np.ravel_multi_index(d.turns[turn].reference, dimensions)
        observed = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in legal]
        if key in seen:
            raise ValueError(f'The development prefix appeared twice at {key}')
        seen.add(key)
        yield key, -1, legal, chosen, candidates, gold, observed
    if menus or seen != audited.keys():
        raise ValueError('Some original development frames were missed')


def development_comparisons(rows, mode, baseline):
    blocks = joint.route.SOURCE/'paired.jsonl.gz'
    parent = FLIGHT.READ(joint.route.SOURCE/'development.json')
    if sha(blocks) != parent['paired']:
        raise ValueError('An original comparator score file changed')
    charts = list(BASE.carrier.load(blocks))
    native = FLIGHT.READ(BASE.carrier.PARENT/'development.json')
    official = native['pinned_protocol']['rules']['official']['controls']
    if tuple(b['channel'] for b in charts) != CHANNELS:
        raise ValueError('The original comparison file does not cover the six noise laws')
    panels = {b['channel']: [name for name in b['methods'] if name not in official] for b in charts}
    ledger = {tuple(r['key']): r for r in rows}
    family = FLIGHT.READ(joint.RECENT/'development.json')['family'] + 2*sum(
        map(len, panels.values())) + len(official)
    summaries, points = {}, []
    for block in charts:
        channel = block['channel']
        selected = panels[channel]
        if selected[0] != BASE.CANDIDATE or len(set(block['methods'])) != len(block['methods']):
            raise ValueError('The original candidate or comparator names changed')
        methods = [ANCHOR, *selected[1:]]
        indices = [block['methods'].index(m) for m in selected[1:]]
        formal = [block['methods'].index(m) for m in official] if channel == 'iid25' else []
        output, formal_output = {}, {}
        for frame in block['values']:
            key = tuple(frame['key'])
            row, previous = ledger[key], frame['points'][baseline]
            prior, current = row['payoffs'][ANCHOR], row['payoffs'][mode]
            q = row['picks']['chosen']
            values = [float(expected(current[q], channel)), float(expected(prior[q], channel)),
                      *(previous[i] for i in indices)]
            for peer in joint.SAME_DECODER:
                j = methods.index(peer)+1
                at = row['picks'][peer]
                values[j] = float(expected(current[at], channel))
            output[key] = values
            if formal:
                formal_output[key] = [values[0], *(previous[i] for i in formal)]
        if output.keys() != ledger.keys():
            raise ValueError('A comparator score did not cover the old development roster')
        scopes = {'all': list(output), 'flights': [k for k in output if k[1].startswith('Flights_')]}
        summaries[channel] = {name: BASE.carrier.native.contrast(keys, [output[key] for key in keys], methods, family)
                              for name, keys in scopes.items()}
        panel = {'channel': channel, 'controls': methods,
                 'scores': [{'key': key, 'points': v} for key, v in output.items()]}
        if formal:
            summaries[channel]['all_official'] = BASE.carrier.native.contrast(
                list(formal_output), list(formal_output.values()), official, family)
            panel.update(official_controls=official, official_scores=[
                {'key': k, 'points': v} for k, v in formal_output.items()])
        points.append(panel)
    return summaries, points, family


def run(data, output, training_only):
    output.mkdir()
    configuration = joint.route.load_configuration()
    source = joint.RECENT/'freeze.json'
    recap_mode = FLIGHT.READ(source)['selected']
    bank = joint.corpus(with_support(joint.source(data, configuration, recap_mode)))
    public = out_of_fold(bank)
    training = list(measure(bank, select_responses(bank, public), checked_frontier('training')))
    overall = {name: effects(training, name) for name in MODES}
    folds = [{name: effects([r for r in training if r['fold'] == i], name) for name in MODES} for i in range(4)]
    admitted = [name for name, s in overall.items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and s['iid25_gain_pp'] > EPS
        and all(f[name]['iid25_gain_pp'] >= -EPS for f in folds)]
    chosen = max(admitted, key=lambda m: (overall[m]['iid25_gain_pp'], -MODES.index(m)), default=None)
    # Choose the exploratory mode before reading any development labels.
    diagnosis = chosen or 'address_conditional_guarded'
    fit_all = fit(bank, np.ones(len(bank.lengths), dtype=bool))
    local, address, conditional = fit_all
    params = {'local': local.tolist(), 'address': address.tolist(),
              'conditional': {k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in asdict(conditional).items()}}
    trace = output/'training.jsonl.gz'
    FLIGHT.DUMP(trace, training)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'reader_and_decoder': sha(source),
                         'training': sha(trace), 'same_read_budget': 1, 'branches': len(bank.lengths),
                         'candidate_rows': len(bank.state), 'mode_for_development': diagnosis, 'parameters': params,
                         'original_service_folds': folds, 'overall': overall, 'admitted': admitted, 'selected': chosen})
    print('Selected:', chosen, 'training outcomes:', overall, flush=True)
    if training_only:
        return
    reference = checked_frontier('development')
    dev = joint.corpus(with_support(development_source(data, configuration, recap_mode, reference)))
    _, probabilities = prediction(dev, np.ones(len(dev.lengths), dtype=bool), fit_all)
    rows = list(measure(dev, select_responses(dev, probabilities), reference))
    summaries, paired, family = development_comparisons(rows, diagnosis, configuration[-1])
    trace = output/'development.jsonl.gz'
    points = output/'paired.jsonl.gz'
    FLIGHT.DUMP(trace, rows)
    FLIGHT.DUMP(points, paired)
    effects_by_service = {name: effects(view, diagnosis) for name, view in
                          [('all', rows), ('flights', [r for r in rows if r['key'][1].startswith('Flights_')])]}
    atomic_json(output/'development.json', {'stage': 'archived_development', 'freeze': sha(freeze),
                 'recorded_branches': sha(trace), 'paired': sha(points), 'family': family, 'mode': diagnosis,
                 'training_admitted': chosen is not None, 'effects': effects_by_service, 'comparisons': summaries})
    print('Development outcomes:', effects_by_service, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--training-only', action='store_true')
    run(**vars(p.parse_args()))
