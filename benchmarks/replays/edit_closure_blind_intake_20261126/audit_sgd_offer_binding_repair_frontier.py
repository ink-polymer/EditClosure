"""Bound remaining SGD errors and matched-read separation under closed edits."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha
from . import audit_sgd_restaurant_property_frontier as previous
from . import verify_sgd_offer_binding as offer
from .sgd_missing_state_witnesses import visible_mentions


ROOT = artifact_path(__file__).parent
PEERS = offer.UPDATE.PEERS
MODES = ('frozen', 'reader_or_surface_one_write', 'arbitrary_one_write', 'arbitrary_closed')


def repairable(before, emitted, target, paid, protected, evidenced):
    missing = emitted != target
    edits = int(missing.sum())
    if not edits:
        return dict.fromkeys(MODES, True)
    allowed = not missing[paid] and (before != target).sum() <= 2 and all(
        not missing[slot] for slot in protected)
    one_write = bool(allowed and edits == 1)
    return {'frozen': False, 'reader_or_surface_one_write': bool(one_write and evidenced[missing].all()),
            'arbitrary_one_write': one_write, 'arbitrary_closed': bool(allowed)}


def audit_frame(dialogue, prefix, fixed, runtime, row, original, composed, patch):
    study = offer.archived.frozen.study
    key, menu, chosen = tuple(row['key']), row['history'], row['address']
    target, observed = study.AUDIT.RANK.factual(dialogue, prefix)
    target = np.asarray(target)
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    gold = np.ravel_multi_index(target, dims)
    visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
    protected = study.ORIG.previous.cue(composed, 'carrier') | study.ORIG.previous.cue(composed, 'preference')
    public = [visible_mentions(visible, domain[y]) for domain, y in zip(dialogue.domains, target, strict=True)]
    evidenced = np.asarray([bool(mentions or y in np.argsort(-prior, kind='stable')[:2])
                            for y, prior, mentions in zip(target, prefix.posterior, public, strict=True)])
    indices = {'candidate': chosen, **{arm: original['peers'][arm] for arm in PEERS}}
    if menu != original['history'] or menu != [[s, t[0]] for s, t in prefix.anchors]:
        raise ValueError(f'The frozen historical read menu changed at {key}')
    address_results, conditions, selected = [], {}, None
    tables = offer.archived.frozen.legal_tables(visible, prefix, fixed, runtime, menu)
    for q, states in tables:
        actual = observed[q]-2
        clean = states[actual]
        anchor = grid[original['decoded'][str(q)][study.SCOPE.parent.ANCHOR]][actual]
        scores = study.ORIG.score(np.ravel_multi_index(states.T, dims), gold, actual)
        if patch is not None and scores != patch['after'][q]:
            raise ValueError(f'The flight amendment did not reproduce at {key}/{q}')
        address_results.append({'paid': menu[q], 'scores': scores, 'distance': int((clean != target).sum()),
                                'correct_under': repairable(anchor, clean, target, menu[q][0], protected, evidenced)})
        if q == chosen:
            selected = clean
        for mode, index in indices.items():
            if index != q:
                continue
            expected = row['expectations'][mode] if patch is None else patch['after'][q]
            if expected != scores:
                raise ValueError(f'The selected frozen score changed at {key}/{mode}')
            conditions[mode] = {s: float(study.ORIG.expect(np.asarray(scores), s)) for s in previous.SCENARIOS}
    if selected is None or len(address_results) != len(menu):
        raise ValueError(f'Incomplete legal address menu at {key}')
    errors = [{'slot': name, 'expected': domain[y], 'emitted': domain[z], 'public_mentions': mentions,
               'in_repair_menu': bool(e), 'protected': i in protected}
              for i, (name, domain, y, z, mentions, e) in enumerate(
                  zip(dialogue.slots, dialogue.domains, target, selected, public, evidenced, strict=True)) if y != z]
    return {'key': key, 'indices': indices, 'n_addresses': len(menu), 'arms': conditions,
            'errors': errors, 'addresses': address_results}


def contrast_coverage(rows, mode, control, *, may_change_read):
    """Optimistically repair candidates, keeping each peer's previously correct responses."""
    support, mandatory_loss, excluded_with_same_read = Counter(), Counter(), 0
    for row in rows:
        chosen, peer = row['indices']['candidate'], row['indices'][control]
        peer_correct = row['addresses'][peer]['correct_under']['frozen']
        alternatives = range(row['n_addresses']) if may_change_read else (chosen,)
        successful = [q for q in alternatives if row['addresses'][q]['correct_under'][mode]]
        dialogue = row['key'][0]
        if not peer_correct and any(q != peer for q in successful):
            support[dialogue] += 1
        elif not peer_correct and successful:
            excluded_with_same_read += 1
        elif peer_correct and not successful and (may_change_read or chosen != peer):
            mandatory_loss[dialogue] += 1
    positive = support-mandatory_loss
    return {'positive_frame_upper': sum(support.values()), 'positive_dialogue_upper': len(positive),
            'forced_loss_frames': sum(mandatory_loss.values()), 'same_read_ties': excluded_with_same_read,
            'optimistic_delta_pp': 100.*(sum(support.values())-sum(mandatory_loss.values()))/len(rows)}


def joint_coverage(rows, mode, floor, *, may_change_read):
    """Choose only one address per frame for all three optimistic contrasts."""
    dialogues = defaultdict(list)
    zero = (0,)*len(PEERS)
    for row in rows:
        peers = tuple(row['indices'][m] for m in PEERS)
        peer_scores = tuple(row['addresses'][q]['correct_under']['frozen'] for q in peers)
        legal = range(row['n_addresses']) if may_change_read else (row['indices']['candidate'],)
        choices = {tuple(int(q != peer and not correct) for peer, correct in zip(peers, peer_scores, strict=True))
                   for q in legal if row['addresses'][q]['correct_under'][mode]}
        # Correct candidates dominate all incorrect responses in this upper bound.
        dialogues[row['key'][0]].append(choices or {tuple(-int(v) for v in peer_scores)})

    counts = {zero}
    for frames in dialogues.values():
        totals = {zero}
        for choices in frames:
            totals = {tuple(a+b for a, b in zip(t, c, strict=True)) for t in totals for c in choices}
        positives = {tuple(int(v > 0) for v in total) for total in totals}
        counts = {tuple(a+b for a, b in zip(c, v, strict=True)) for c in counts for v in positives}
    best = max(counts, key=lambda c: (tuple(sorted(c)), c))
    return {'best_weakest_contrast_positive_dialogues': min(best),
            'one_best_joint_support_vector': dict(zip(PEERS, best, strict=True)),
            'could_reach_positive_count_floor': min(best) >= floor}


def summarize(rows, family):
    n = len({r['key'][0] for r in rows})
    wrong = [r for r in rows if r['errors']]
    floor = previous.exact_positive_floor(n, family)
    scores = np.asarray([r['arms']['candidate']['iid25'] for r in rows])
    expect = offer.archived.frozen.study.ORIG.expect
    maximum = np.asarray([expect(np.asarray([a['scores'] for a in row['addresses']]), 'iid25').max() for row in rows])
    return {'frames': len(rows), 'dialogues': n, 'clean_error_frames': len(wrong),
            'clean_errors_by_service': dict(Counter(r['key'][1] for r in wrong).most_common()),
            'wrong_slots': dict(Counter(s['slot'] for r in wrong for s in r['errors']).most_common()),
            'clean_minimum_positive_dialogues': floor,
            'iid25_current_and_fixed_decoder_read_ceiling_pct': [100.*float(x.mean()) for x in (scores, maximum)],
            'clean_error_frames_unreachable_any_response': sum(
                not any(a['scores'][1] for a in r['addresses']) for r in wrong),
            'modes': {m: {'fixed_read_repairs': sum(r['addresses'][r['indices']['candidate']]['correct_under'][m] for r in wrong),
                          'any_read_repairs': sum(any(a['correct_under'][m] for a in r['addresses']) for r in wrong),
                          'fixed_read': {p: contrast_coverage(rows, m, p, may_change_read=False) for p in PEERS},
                          'any_read': {p: contrast_coverage(rows, m, p, may_change_read=True) for p in PEERS},
                          'joint_fixed_read': joint_coverage(rows, m, floor, may_change_read=False),
                          'joint_any_read': joint_coverage(rows, m, floor, may_change_read=True)}
                      for m in MODES}}


def run(data, output):
    study = offer.archived.frozen.study
    protocol = offer.gate.pinned_protocol(sgd_candidate=offer.UPDATE.OFFER_BINDING_MODE)
    runtime = protocol['sgd_prediction']['quantity_revision']
    latest = ROOT/'sgd-offer-binding'/'development.json'
    old_archive = offer.archived.PARENT/'development.jsonl.gz'
    original_archive = study.ROOT/'development.jsonl.gz'
    review = offer.native.read(latest)
    old = study.AUDIT.read(study.ROOT/'summary.json')
    if (review['training_sha256'] != runtime[offer.UPDATE.OFFER_BINDING_MODE]['freeze']
            or review['baseline_sha256'] != sha(old_archive) or old['development'] != sha(original_archive)):
        raise ValueError('The frozen SGD inputs changed')
    source = study.ORIG.indexed(study.SCOPE.parent.load(old_archive))
    earlier = study.ORIG.indexed(study.SCOPE.parent.load(original_archive))
    patches = {tuple(row['key']): row['modes'][review['selected']] for row in review['changes'] if row['modes']}
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    _, _, (_, original, composed) = study.SCOPE.read_input('development')
    rows = []
    for dialogue, prefix in offer.archived.frozen.streams(data, False):
        key = prefix.cluster, prefix.service, prefix.turn
        row, parent = source.pop(key), earlier.pop(key)
        ledger = {**original[key], 'history': parent['history'], 'peers': parent['peers']}
        rows.append(audit_frame(dialogue, prefix, fixed, runtime, row, ledger, composed[key], patches.pop(key, None)))
    if source or patches or earlier or len(rows) != 758:
        raise ValueError('The locked development roster did not reproduce')
    views = {'all': rows, 'unseen_service': [r for r in rows if r['key'][1] not in cuts['seen_services']]}
    summary = {name: summarize(panel, review['family']) for name, panel in views.items()}
    atomic_json(output, {'stage': 'sgd_offer_binding_development_terminal_and_match_frontier',
                         'source': sha(__file__), 'development': sha(latest), 'parent': sha(old_archive),
                         'runtime': runtime[offer.UPDATE.OFFER_BINDING_MODE], 'read_budget': 1,
                         'family': review['family'], 'legal_addresses': sum(r['n_addresses'] for r in rows),
                         'views': summary, 'records': rows})
    print({name: {k: v for k, v in result.items() if k != 'modes'} for name, result in summary.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', 'output'):
        cli.add_argument('--'+arg, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
