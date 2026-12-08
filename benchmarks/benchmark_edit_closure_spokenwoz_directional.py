"""Compare closed directional edits on top of the frozen one-read decoder."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_joint_read as prior
from . import edit_closure_spokenwoz_directional as directions
from .edit_closure_open_replan import materialize


factor, reader, decision = prior.factor, prior.reader, prior.decision
METHODS = prior.previous.METHODS
MODES = ('reserve', 'user_pair', 'system_commitment', 'user_then_system')
REPORT = (*MODES[1:], 'locked')
CONTROLS = ('reserve', 'joint_rank', *METHODS[1:])
FAMILY = 5*len(prior.SLICES)*len(REPORT)*len(CONTROLS)*2


def public_evidence(visible, frozen):
    prefix = prior.previous.visible_prefix(visible.dialogue, visible.turn.timestamp)
    return directions.role_facts(prefix, frozen['fitted'][0].place_names)


def evaluate_branches(visible, case, paid, local, responses, evidence, frozen, trust):
    world = case.frame.case.worlds
    view = decision.decision_view(case.frame, paid, trust, case.prefix)
    original = factor.frozen_choices(case, view, responses, frozen, local)
    local_anchor = case.base.case.worlds[case.base.start].answer if local else None
    for response, index in zip(responses, original, strict=True):
        plan = world[index].plan
        initial = materialize(world[index], paid, response)
        closed = (plan, *directions.proposals(plan, initial, *evidence, paid, response, visible.public,
                                             visible.fields, local_anchor=local_anchor))
        assert prior.resolve(plan, {paid: response}) == initial
        assert all(all(not isinstance(a, tuple) or a == paid for a in p) for p in closed)
        assert all(p[:3] == plan[:3] for p in closed)
        if not any(initial):
            assert all(p == plan for p in closed)
        if local:
            for p in closed:
                state = prior.resolve(p, {paid: response})
                assert sum(a != b for a, b in zip(state, local_anchor, strict=True)) <= 1
        yield closed


def hits(plans, q, observed, reference):
    return [int(prior.valid(prior.resolve(p, {q: observed}), reference)) for p in plans]


def select_on_training(frames, frozen, parser):
    rng = np.random.default_rng(50134)
    records = []
    for i, raw in enumerate(frames, 1):
        visible = prior.public_frame(raw)
        evidence = public_evidence(visible, frozen)
        if not any(any(roles) for roles in evidence):
            records.append((raw.key[0], np.zeros(len(MODES)), np.zeros(len(MODES), dtype=int)))
            continue
        case = factor.setup(visible, frozen, parser)
        paid = factor.address_map(case.base)['closed']
        names = case.frame.case.priors[paid][0]
        responses = (raw.hidden[paid], names[rng.integers(len(names))])
        plans = tuple(evaluate_branches(visible, case, paid, False, responses, evidence, frozen, parser['trust']))
        correctness = np.asarray([hits(plan, paid, value, raw.turn.reference)
                                  for plan, value in zip(plans, responses, strict=True)])
        measured = np.asarray([1.-prior.guard.NOISE, prior.guard.NOISE]) @ correctness
        records.append((raw.key[0], measured-measured[0], correctness[0]-correctness[0][0]))
    assert len(records) == i == 1834
    groups = np.asarray([g for g, *_ in records])
    delta = np.stack([d for _, d, _ in records])
    clean = np.stack([d for _, _, d in records])
    table, oof = [], []
    for fit, held in GroupKFold(n_splits=4).split(groups, groups=groups):
        assert not set(groups[fit]) & set(groups[held])
        # Payoff is frame-weighted; ties favor the incumbent.
        chosen = int(delta[fit].mean(axis=0).argmax())
        oof.extend(delta[held, chosen])
        table.append({'fit_choice': MODES[chosen], 'held_pp': float(100.*delta[held, chosen].mean()),
                      'held_dialogues': sorted(set(groups[held]))})
    best = int(delta.mean(axis=0).argmax())
    locked = MODES[best] if float(np.mean(oof)) > 0. else 'reserve'
    stats = {'frames': len(records), 'dialogues': len(set(groups)), 'mode': locked,
             'eligible_for_rule_choice': bool(float(np.mean(oof)) > 0.), 'oof_pp': float(100.*np.mean(oof)),
             'rule_train_pp': dict(zip(MODES, (100.*delta.mean(axis=0)).tolist(), strict=True)), 'folds': table,
             'train_repairs': dict(zip(MODES, (clean > 0).sum(axis=0).tolist(), strict=True)),
             'train_losses': dict(zip(MODES, (clean < 0).sum(axis=0).tolist(), strict=True))}
    return locked, stats


def replay(raw, archived, frozen, parser, locked):
    visible = prior.public_frame(raw)
    evidence = public_evidence(visible, frozen)
    case = factor.setup(visible, frozen, parser)
    addresses = factor.address_map(case.base)
    assert {m: list(q) for m, q in addresses.items()} == archived['addresses']
    cache, scores, plans = {}, {}, {}
    for method, paid in addresses.items():
        local = method in ('independent', 'same_read_independent')
        assert paid in raw.fields and paid[1] < raw.turn.timestamp
        if (paid, local) not in cache:
            vocab = case.frame.case.priors[paid][0]
            values = (*vocab, raw.hidden[paid])
            batches = tuple(evaluate_branches(visible, case, paid, local, values, evidence, frozen, parser['trust']))
            flags = np.asarray([hits(p, paid, y, raw.turn.reference) for p, y in zip(batches, values, strict=True)])
            score = np.column_stack(((1.-prior.guard.NOISE)*flags[-1]+prior.guard.NOISE*flags[:-1].mean(axis=0), flags[-1]))
            cache[paid, local] = score.tolist(), batches[-1]
        score, action = cache[paid, local]
        assert np.allclose(score[0], archived['scores'][method]['reserve'], rtol=0., atol=1e-12)
        if not archived['active']:
            assert all(b[0]+1e-12 >= score[0][0] and b[1] >= score[0][1] for b in score)
        scores[method] = dict(zip(MODES, score, strict=True))
        scores[method]['locked'] = scores[method][locked]
        plans[method] = dict(zip(MODES, action, strict=True))
        plans[method]['locked'] = plans[method][locked]
    return {'key': raw.key, 'active': archived['active'], 'target': archived['target'], 'addresses': addresses,
            'scores': scores, 'plans': plans, 'joint_rank': archived['joint_rank']}


def summary(rows):
    out = {}
    for group, accepts in prior.SLICES.items():
        relevant = [r for r in rows if accepts(r['active'])]
        result = {m: {k: np.asarray([r['scores'][m][k] for r in relevant]) for k in (*MODES, 'locked')}
                  for m in METHODS}
        old_rank = np.asarray([r['joint_rank'] for r in relevant])
        diffs = {}
        for mode in REPORT:
            control = {'reserve': result['closed']['reserve'], 'joint_rank': old_rank,
                       **{m: result[m][mode] for m in METHODS[1:]}}
            diffs.update({f'{mode}/{m}': result['closed'][mode]-v for m, v in control.items()})
        delta = np.column_stack(tuple(diffs.values()))
        delta[np.abs(delta) < 1e-12] = 0.
        n, values = reader.previous.independent_units([r['key'] for r in relevant], delta)
        intervals = factor.previous.all_panel_intervals(np.column_stack((n, values)), FAMILY)
        out[group] = {'frames': len(relevant), 'dialogues': len(n),
                      'percent': {m: {k: (100*v.mean(axis=0)).tolist() for k, v in a.items()} for m, a in result.items()},
                      'rank_percent': (100*old_rank.mean(axis=0)).tolist(),
                      'paired_pp': dict(zip(diffs, intervals, strict=True)),
                      'clean_events': {m: dict(Counter(int(a-b) for a, b in zip(result['closed'][m][:, 1],
                                                        result['closed']['reserve'][:, 1], strict=True)))
                                       for m in REPORT}}
    target = [row for row in rows if row['target']]
    out['target'] = {'frames': len(target), 'hits': {m: sum(r['scores']['closed'][m][1] for r in target)
                                                   for m in (*MODES, 'locked')}}
    return out


def run(paths):
    old = paths.previous/'freeze.json'
    receipt = reader.read(old)
    files = {'model': paths.prior/'model.joblib', 'split': paths.split/'roster.json',
             'ranking': paths.ranking/'roster.json', 'official': paths.official_roster}
    assert receipt['inputs'] == {k: sha(p) for k, p in files.items()} and receipt['read_budget'] == 1
    assert receipt['noise'] == prior.guard.NOISE == .25
    parser, frozen = map(joblib.load, (reader.PARSER, files['model']))
    assert parser['weight_sha'] == receipt['mpnet']
    split, ranking, official = (reader.read(files[k]) for k in ('split', 'ranking', 'official'))
    transfer = factor.previous.alias.transfer
    transfer.check_partitions({**split['cohorts'], 'ranking': ranking['dialogues']})
    train = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    assert len(train) == 1834 and {r.key for r in train} == {(d['dialogue'], t) for d in split['cohorts']['fit'] for t in d['turns']}
    paths.output.mkdir()
    locked, report = select_on_training(train, frozen, parser)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'directions': sha(directions.__file__), 'previous': sha(old),
                         'inputs': receipt['inputs'], 'mpnet': receipt['mpnet'], 'read_budget': 1, 'noise': .25,
                         'training': report, 'stage': 'existing_development', 'ci_family': FAMILY})
    print({k: v for k, v in report.items() if k != 'folds'}, flush=True)
    sources = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
               'ranking': transfer.ranking_frames(paths, parser, ranking['dialogues'],
                                                  reader.read(paths.ranking/'freeze.json')['text_sha']),
               'official': factor.previous.alias.official_frames(paths, parser, official)}
    result, pooled = {}, []
    for tag, source in sources.items():
        old_rows = reader.read(paths.previous/f'{tag}.json')
        assert old_rows['freeze'] == sha(old)
        records = {tuple(r['key']): r for r in old_rows['records']}
        rows = []
        for raw in source:
            former = records.pop(raw.key)
            baseline = {k: v for k, v in former['addresses'].items() if k != 'adaptive'}
            rows.append(replay(raw, {**former, 'addresses': baseline}, frozen, parser, locked))
            if len(rows) % 200 == 0:
                print(tag, len(rows), flush=True)
        assert not records
        atomic_json(paths.output/f'{tag}.json', {'freeze': sha(freeze), 'records': rows})
        result[tag] = summary(rows)
        if tag == 'official':
            ids = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            result['official_distinct'] = summary([r for r in rows if r['key'][0] in ids])
        else:
            pooled.extend(rows)
    result['archived_pooled'] = summary(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'previous', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
