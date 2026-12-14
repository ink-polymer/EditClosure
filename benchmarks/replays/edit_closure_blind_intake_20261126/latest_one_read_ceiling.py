"""Audit the current frozen one-read decoders on historical development data."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_fresh_english_venue_guard as guard
from benchmarks import edit_closure_public_response_recovery as recovery
from benchmarks.edit_closure_open_replan import materialize, opening
from experiments.io import atomic_json, sha
from . import english_paid_route_joint_replay as joint
from . import english_terminal_ceiling as terminal
from . import sgd_booking_quantity_replay as sgd


EPS = 1e-10
RESULTS = artifact_path(__file__).parent
ENGLISH = RESULTS/'public-response-recovery-scoped'/'development.json'
SGD = RESULTS/'sgd-booking-quantities'
RUN, JOIN, PREV = joint.RUN, joint.JOIN, joint.PREV


def audit_address(frame, public, prefix, section, messages, index, context, models, edits):
    case = frame.case
    paid = case.fields[index]
    legal = set(case.fields)
    actual, alphabet = case.hidden[paid], set(case.priors[paid][0])
    pools, branches = PREV.read_scenarios(frame, public, prefix, section, messages, index, context, models)
    pools = {value: row for row in pools for value in RUN.response_values(row)}
    seen, exact, clean = set(), np.zeros(2), None
    preserved_ceiling = 0.
    causes = Counter()
    for event, variants in branches:
        for response in RUN.response_values(event):
            if response in seen:
                raise ValueError('The frozen response law repeated a reply')
            seen.add(response)
            published = edits.apply(event, response, variants['candidate'])
            if opening(published.world) not in (None, paid):
                raise ValueError('The frozen decoder opened an unpaid field')
            raw = materialize(published.world, paid, response)
            shown = published.render(raw)
            anchors = tuple(zip(published.world.plan, raw, shown, strict=True))
            pool = pools[response]
            donors = [{incumbent} | {
                (atom, response, response) if atom == paid and value == pool.response else (atom, value, value)
                for atom, value in options if not isinstance(atom, tuple) or atom in legal
            } for incumbent, options in zip(anchors, pool.pools, strict=True)]
            wrong, missing, reason, _, preserved = terminal.classify(anchors, donors, case.reference, case.sources)
            copy = sum(s >= 0 and JOIN.signature(atom) == s
                       for s, atom in zip(case.sources, published.world.plan[3:], strict=True))
            weight = .75*(response == actual) + .25*(response in alphabet)/len(alphabet)
            exact += weight*np.asarray([not wrong, copy])
            preserved_ceiling += weight*preserved
            if wrong:
                causes[reason] += weight
            if response == actual:
                clean = {'exact': not wrong, 'copy_hits': copy, 'reason': reason,
                         'wrong_slots': wrong, 'missing_slots': missing}
    if seen != alphabet | {actual} or clean is None or not isclose(
            exact[0] + sum(causes.values()), 1., rel_tol=0., abs_tol=EPS):
        raise ValueError('The one-read response probability mass did not reconcile')
    return {'address': paid, 'expected': exact.tolist(), 'clean': clean,
            'copy_preserving_pool_ceiling': preserved_ceiling, 'miss_mass_by_cause': dict(causes)}


def english_report(rows, archive):
    score = np.array([row['candidate'] for row in archive])
    lookup = {tuple(row['key']): i for i, row in enumerate(archive)}
    address_scores, pool_scores = score.copy(), score.copy()
    copy_scores = score.copy()
    causes = Counter()
    for row in rows:
        i = lookup[tuple(row['key'])]
        selected, alternatives = row['selected'], row['alternatives']
        causes.update(selected['miss_mass_by_cause'])
        menu = [selected, *alternatives]
        # The one selected address is held fixed for the complete reply law.
        keep_copy = [a for a in menu if a['expected'][1] >= score[i, 1] - EPS]
        address_scores[i, 0] = max(a['expected'][0] for a in keep_copy)
        pool_scores[i, 0] = max(a['copy_preserving_pool_ceiling'] for a in keep_copy)
        # A separate ceiling allows more COPY hits while retaining exact-state expectation.
        copy_scores[i, 1] = max(a['expected'][1] for a in menu if a['expected'][0] >= score[i, 0] - EPS)
    denoms = [len(archive), sum(row['endpoints'] for row in archive)]
    def pct(values):
        return (100*values.sum(axis=0)/denoms).tolist()

    return {'frames': len(archive), 'endpoints': denoms[1], 'residual_frames': len(rows), 'frozen_pct': pct(score),
            'legal_address_ceiling_pct': pct(address_scores), 'copy_preserving_pool_ceiling_pct': pct(pool_scores),
            'copy_address_ceiling_pct': pct(copy_scores), 'fixed_address_miss_mass': dict(causes),
            'address_gain_frames': int(np.count_nonzero(address_scores[:, 0] - score[:, 0] > EPS)),
            'pool_gain_frames': int(np.count_nonzero(pool_scores[:, 0] - address_scores[:, 0] > EPS)),
            'copy_address_gain_frames': int(np.count_nonzero(copy_scores[:, 1] - score[:, 1] > EPS))}


def english(paths):
    ids = guard.identities(guard.RESPONSE_MODE)
    response = ids[guard.RESPONSE_MODE]
    archive = RUN.intake.read(ENGLISH)
    if archive['freeze'] != response['freeze']:
        raise ValueError('The English archive does not match the frozen decoder')
    models, frozen = guard.load_models(paths)
    decoder = guard.single.Candidate(guard.accepted.Candidate(frozen))
    decoder = guard.attribute.Candidate(decoder, frozen.catalog, tuple(ids[guard.ATTRIBUTE_MODE]['roles']))
    decoder = guard.joint.Candidate(decoder, frozenset(map(tuple, ids[guard.JOINT_MODE]['blocked'])))
    decoder = guard.offer.Candidate(decoder, frozen.catalog, frozenset(ids[guard.OFFER_MODE]['roles']))
    decoder = recovery.Candidate(decoder, frozen.catalog, tuple(response['roles']))
    release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    parser, _, _, selector, reader = models.fitted[:5]
    output = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        by_id = {d['dialogue_id']: d for d in raw}
        roster = archive['groups'][section]['records']
        saved = {tuple(row['key']): row for row in roster}
        results = []
        for frame in frames:
            key = d, t = frame.case.dialogue, frame.case.turn
            row = saved.pop(key)
            if 1.-row['candidate'][0] <= EPS and row['endpoints']-row['candidate'][1] <= EPS:
                continue
            prefix = JOIN.visible_prefix(by_id[d], t)
            messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            public = decoder.public_frame(frame)
            context = PREV.COMBO.context(public, prefix, section, models)
            chosen, edits = decoder.prepare(public, prefix, section, messages, context[-1]['frozen'], models)
            args = frame, public, prefix, section, messages
            selected = audit_address(*args, chosen, context, models, edits)
            if list(selected['address']) != row['read']:
                raise ValueError(f'The frozen English address changed at {key}')
            np.testing.assert_allclose(selected['expected'], row['candidate'], rtol=0., atol=EPS)
            alternatives = [audit_address(*args, q, context, models, edits)
                            for q in range(len(frame.case.fields)) if q != chosen]
            results.append({'key': key, 'selected': selected, 'alternatives': alternatives})
            if len(results) % 8 == 0:
                print(section, len(results), 'residuals checked', flush=True)
        if saved:
            raise ValueError('The English development roster changed')
        summary = english_report(results, roster)
        output[section] = {'summary': summary, 'records': results}
        print(section, summary, flush=True)
    if output.keys() != archive['groups'].keys():
        raise ValueError('An English development view was omitted')
    return {'archive': sha(ENGLISH), 'release': sha(paths.data/'val.json.zip'), 'views': output}


def sgd_report(batch, mode, family):
    report = {}
    controls = ('published', sgd.BASE, *sgd.ORIG.PEERS)
    payoffs, reachable = [], []
    for row in batch:
        points = np.asarray(row['scores'][mode])
        if len(row['history']) != len(points) or not 0 <= row['chosen'] < len(points):
            raise ValueError('The ledger does not cover the legal read menu')
        available = bool(points[:, 1].any())
        if available == row['unreachable'][mode]:
            raise ValueError('The reachability flag contradicts the complete response table')
        payoffs.append(points)
        reachable.append(available)
    reachable = np.asarray(reachable)
    for noise in sgd.SCOPE.SCENARIOS:
        current = sgd.values(batch, mode, noise)
        outcomes = [sgd.ORIG.expect(points, noise) for points in payoffs]
        factual = [values[row['chosen']] for row, values in zip(batch, outcomes, strict=True)]
        np.testing.assert_allclose(factual, current, rtol=0., atol=EPS)
        best = np.asarray([values.max() for values in outcomes])
        original = [sgd.values(batch, sgd.BASE, noise), *(sgd.values(batch, mode, noise, m) for m in sgd.ORIG.PEERS)]
        report[noise] = {
            'frozen_pct': 100*float(current.mean()), 'legal_address_ceiling_pct': 100*float(best.mean()),
            'gain_frames': int(np.count_nonzero(best-current > EPS)),
            'no_terminal_in_any_response_frames': int((~reachable).sum()),
            'miss_mass': {'terminal_absent': float((1.-best[~reachable]).sum()),
                          'address_choice': float((best-current).sum()),
                          'terminal_present_but_best_address_fails': float((1.-best[reachable]).sum())},
            'oracle_vs_controls': gate.comparisons(batch, np.column_stack([best, current, *original])[:, :, None],
                                                   {'metrics': ['state'], 'controls': controls}, family)['state'],
        }
        if abs(sum(report[noise]['miss_mass'].values()) - (1.-current).sum()) > EPS:
            raise ValueError('The SGD miss decomposition did not reconcile')
    return {'frames': len(batch), 'scenarios': report}


def sgd_archived():
    summary, freeze, trace = (SGD/name for name in ('summary.json', 'freeze.json', 'development.jsonl.gz'))
    spec, model = sgd.AUDIT.read(summary), sgd.AUDIT.read(freeze)
    if (spec['freeze'] != sha(freeze) or spec['development'] != sha(trace)
            or model['read_budget'] != 1 or model['source'] != sha(sgd.__file__)):
        raise ValueError('The SGD ceiling requires the original one-read ledger and decoder')
    rows = sgd.SCOPE.parent.load(trace)
    indexed = sgd.ORIG.indexed(rows)
    seen = set(sgd.AUDIT.read(sgd.AUDIT.INPUTS['calibrated'])['seen_services'])
    views = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen],
             'unseen': [r for r in rows if r['key'][1] not in seen]}
    if len(indexed) != 758 or len(rows) != len(indexed):
        raise ValueError('The SGD development roster changed')
    family = spec['family'] + len(views)*len(sgd.SCOPE.SCENARIOS)*(2 + len(sgd.ORIG.PEERS))
    results = {name: sgd_report(batch, model['selected'], family) for name, batch in views.items()}
    for name, view in results.items():
        print(name, {k: (v['frozen_pct'], v['legal_address_ceiling_pct']) for k, v in view['scenarios'].items()},
              flush=True)
    return {'archive': sha(trace), 'freeze': sha(freeze), 'family': family, 'views': results}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('english', 'sgd'))
    for flag in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        parser.add_argument('--'+flag, required=flag == 'output', type=Path)
    paths = parser.parse_args()
    results = english(paths) if paths.task == 'english' else sgd_archived()
    atomic_json(paths.output, {'stage': 'historical_development_label_oracle', 'source': sha(__file__),
                               'read_budget': 1, 'task': paths.task, **results})
