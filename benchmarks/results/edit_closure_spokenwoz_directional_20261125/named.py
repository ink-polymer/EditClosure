"""Recheck system-confirmed endpoints with open-name evidence."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_spokenwoz_directional as exp
from benchmarks.edit_closure_open_spans import ENTITY_END
from experiments.io import atomic_json, sha


GENERIC_START = frozenset('your our their his her my this that these those any another its same'.split())
CONTROLS = ('reserve', 'joint_rank', 'system_commitment', *exp.METHODS[1:])
FAMILY = exp.FAMILY+5*len(exp.prior.SLICES)*len(CONTROLS)*2


def names_only(evidence, catalog):
    users, systems = evidence
    filtered = []
    for fact in systems:
        words = fact.token.split() if fact else ()
        eligible = (bool(words) and words[0] not in GENERIC_START
                    and (fact.token in catalog or 2 <= len(words) <= 7 and words[-1] in ENTITY_END))
        filtered.append(fact if eligible else None)
    return users, tuple(filtered)


def score(visible, case, q, local, values, evidence, frozen, trust, gold):
    plans = tuple(exp.evaluate_branches(visible, case, q, local, values, evidence, frozen, trust))
    hits = np.asarray([exp.hits(p, q, value, gold)[2] for p, value in zip(plans, values, strict=True)])
    return hits, plans[-1][2]


def measure(raw, archive, frozen, parser):
    visible = exp.prior.public_frame(raw)
    evidence = exp.public_evidence(visible, frozen)
    admitted = names_only(evidence, frozen['fitted'][0].place_names)
    case = exp.factor.setup(visible, frozen, parser) if admitted != evidence and any(admitted[1]) else None
    measured, plans, cache = {}, {}, {}
    for method, address in archive['addresses'].items():
        q, local = tuple(address), method in ('independent', 'same_read_independent')
        assert q in visible.fields and q[1] < raw.turn.timestamp
        before = archive['scores'][method]
        if not any(admitted[1]):
            value, plan = before['reserve'], archive['plans'][method]['reserve']
        elif admitted == evidence:
            value, plan = before['system_commitment'], archive['plans'][method]['system_commitment']
        else:
            if (q, local) not in cache:
                values = (*case.frame.case.priors[q][0], raw.hidden[q])
                hits, selected = score(visible, case, q, local, values, admitted, frozen, parser['trust'], raw.turn.reference)
                cache[q, local] = [.75*int(hits[-1])+.25*float(hits[:-1].mean()), int(hits[-1])], selected
            value, plan = cache[q, local]
        if not archive['active']:
            assert value == before['reserve']
        measured[method], plans[method] = value, plan
    return {**{k: archive[k] for k in ('key', 'active', 'target', 'addresses', 'joint_rank')},
            'before': archive['scores']['closed']['reserve'], 'previous_system': archive['scores']['closed']['system_commitment'],
            'named': measured, 'plans': plans, 'kept': [f.token if f else None for f in admitted[1]],
            'removed': [e.token for e, y in zip(evidence[1], admitted[1], strict=True) if e and not y]}


def table(rows):
    out = {}
    for group, accept in exp.prior.SLICES.items():
        chosen = [r for r in rows if accept(r['active'])]
        values = {m: np.asarray([r['named'][m] for r in chosen]) for m in exp.METHODS}
        cmp = {'reserve': np.asarray([r['before'] for r in chosen]), 'joint_rank': np.asarray([r['joint_rank'] for r in chosen]),
               'system_commitment': np.asarray([r['previous_system'] for r in chosen]),
               **{m: values[m] for m in exp.METHODS[1:]}}
        diff = np.column_stack([values['closed']-cmp[m] for m in CONTROLS])
        diff[np.abs(diff) < 1e-12] = 0.
        n, sums = exp.reader.previous.independent_units([r['key'] for r in chosen], diff)
        intervals = exp.factor.previous.all_panel_intervals(np.column_stack((n, sums)), FAMILY)
        events = values['closed'][:, 1]-cmp['reserve'][:, 1]
        out[group] = {'frames': len(chosen), 'dialogues': len(n),
                      'percent': {k: (100.*s.mean(axis=0)).tolist() for k, s in {'named': values['closed'], **cmp}.items()},
                      'paired_pp': dict(zip(CONTROLS, intervals, strict=True)),
                      'clean_repairs': int((events > 0).sum()), 'clean_losses': int((events < 0).sum())}
    targets = [r for r in rows if r['target']]
    out['target'] = {'frames': len(targets), 'clean_named': sum(r['named']['closed'][1] for r in targets)}
    return out


def reconstruct_probes(rows, raw, frozen, parser):
    # Re-evaluate clean and noisy scored branches without relying on either reused ledger.
    groups = (lambda r: bool(r['removed']) and not any(r['kept']),
              lambda r: any(r['kept']), lambda r: not any(r['kept']) and not r['removed'])
    picked = [next((r for r in rows if pred(r)), None) for pred in groups]
    for r in (r for r in picked if r):
        frame = raw[tuple(r['key'])]
        visible = exp.prior.public_frame(frame)
        case = exp.factor.setup(visible, frozen, parser)
        q = tuple(r['addresses']['closed'])
        evidence = names_only(exp.public_evidence(visible, frozen), frozen['fitted'][0].place_names)
        values = (*case.frame.case.priors[q][0], frame.hidden[q])
        result, plan = score(visible, case, q, False, values, evidence, frozen, parser['trust'], frame.turn.reference)
        assert tuple(r['plans']['closed']) == plan or r['plans']['closed'] == [list(a) if isinstance(a, tuple) else a for a in plan]
        np.testing.assert_allclose(r['named']['closed'], [.75*int(result[-1])+.25*result[:-1].mean(), int(result[-1])],
                                   atol=1e-12, rtol=0.)


def run(paths):
    read = exp.reader.read
    anchor = paths.run/'freeze.json'
    old = read(anchor)
    addresses = {'model': paths.prior/'model.joblib', 'split': paths.split/'roster.json',
                 'ranking': paths.ranking/'roster.json', 'official': paths.official_roster}
    assert old['inputs'] == {k: sha(p) for k, p in addresses.items()}
    assert old['source'] == sha(exp.__file__) and old['directions'] == sha(exp.directions.__file__)
    parser, frozen = map(joblib.load, (exp.reader.PARSER, addresses['model']))
    assert parser['weight_sha'] == old['mpnet']
    split, ranking, official = (read(addresses[k]) for k in ('split', 'ranking', 'official'))
    transfer = exp.factor.previous.alias.transfer
    paths.output.mkdir()
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'unfiltered': sha(anchor), 'inputs': old['inputs'],
                         'read_budget': 1, 'noise': .25, 'stage': 'after_error_development', 'ci_family': FAMILY})
    decoded = {'fresh': exp.reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
               'ranking': transfer.ranking_frames(paths, parser, ranking['dialogues'],
                                                  read(paths.ranking/'freeze.json')['text_sha']),
               'official': exp.factor.previous.alias.official_frames(paths, parser, official)}
    out, archive = {}, []
    for label, stream in decoded.items():
        earlier = read(paths.run/f'{label}.json')
        assert earlier['freeze'] == sha(anchor)
        raw = {r.key: r for r in stream}
        assert raw.keys() == {tuple(r['key']) for r in earlier['records']}
        rows = [measure(raw[tuple(r['key'])], r, frozen, parser) for r in earlier['records']]
        reconstruct_probes(rows, raw, frozen, parser)
        atomic_json(paths.output/f'{label}.json', {'freeze': sha(freeze), 'records': rows})
        out[label] = table(rows)
        if label == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            out['official_distinct'] = table([r for r in rows if r['key'][0] in distinct])
        else:
            archive.extend(rows)
        print('Verified named endpoint filter on', label, len(rows), flush=True)
    out['archived_pooled'] = table(archive)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': out})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'run', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
