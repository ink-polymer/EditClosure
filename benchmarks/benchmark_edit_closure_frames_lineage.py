"""Separate read coverage, rebind candidates, and gate errors on internal Frames folds."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_frames_confidence as previous
from . import edit_closure_frames_binding as binding
from . import edit_closure_frames_confidence as decode
from . import edit_closure_frames_data as data
from . import edit_closure_frames_native as native


PREVIOUS = data.RESULTS/'edit_closure_frames_confidence_20261206/structured'
FAMILY = previous.FAMILY+16


def fixed_inputs():
    freeze = data.intake.read(PREVIOUS/'gate-selection.json')
    if sha(PREVIOUS/'final-heads.joblib') != freeze['model_sha']:
        raise ValueError('The preceding frozen experiment changed')
    return joblib.load(PREVIOUS/'final-heads.joblib'), freeze


def discrimination(link, target, incumbent, menu, table):
    """Offline witness using official earlier values, including the unbought ones."""
    if not target or not incumbent or target == incumbent:
        return set()
    witnesses = set()
    for slot, requested in link.cues.items():
        correct, incorrect = (target, slot), (incumbent, slot)
        if (correct in menu and incorrect in menu and set(table[correct]).intersection(requested)
                and not set(table[incorrect]).intersection(requested)):
            witnesses.update((correct, incorrect))
    return witnesses


def diagnose(cases, assets, ranker, gate, cutoff):
    counts = Counter()
    rates = Counter()
    predicted_source_deltas = []
    for public, earlier, turn in cases:
        bundles, q, clean, alphabet, gold, truth = decode.process_case(public, earlier, turn, assets, ranker)
        source_menu = set(public.menu)
        true_log = {(f['frame_id'], s): value for f in earlier
                    for s, value in native.info(f['info']).items()}
        observed = next(p for choices, p, _ in bundles if clean in choices)
        locked = observed['fixed_plan'][1]
        proposed = observed['ungated'][1]
        counts['frames'] += 1
        counts['scored_links'] += sum(bool(x) for x in truth)
        for i, (link, target, incumbent) in enumerate(zip(public.links, truth, locked, strict=True)):
            if not target:
                continue
            cue_addresses = {addr for addr in public.menu if addr[1] in link.cues}
            counts['links_with_legal_explicit_cue'] += bool(cue_addresses)
            counts['links_whose_read_addresses_a_cue'] += q in cue_addresses
            if incumbent == target:
                continue
            counts['wrong_locked_links'] += 1
            counts['wrong_locked_links_with_nonhistorical_guess'] += incumbent == 0
            possibilities = discrimination(link, target, incumbent, source_menu, true_log)
            counts['wrong_links_distinguishable_by_some_read'] += bool(possibilities)
            counts['wrong_links_with_distinguishing_read'] += q in possibilities
            counts['distinguished_links_fixed_by_raw_clean_proposal'] += q in possibilities and proposed[i] == target
            counts['wrong_links_fixed_by_raw_clean_proposal'] += proposed[i] == target
        for values, plans, evidence in bundles:
            fixed, offer = plans['fixed_plan'], plans['ungated']
            if fixed[1] == offer[1]:
                continue
            f = evidence[True]
            expected = gate.deltas.predict(gate.vectorizer.transform([f]))[0]
            predicted_source_deltas.append(float(expected[1]))
            _, accepted = decode.merge(fixed, offer, f, expected, cutoff)
            x, xu = decode.conditional_points(fixed, q, values, alphabet, clean, gold, truth)
            y, yu = decode.conditional_points(offer, q, values, alphabet, clean, gold, truth)
            net = .75*(y[1]-x[1]) + .25*(yu[1]-xu[1])/len(alphabet)
            mass = .75*int(clean in values) + .25*len(values & alphabet)/len(alphabet)
            counts['responses_with_source_proposal_groups'] += 1
            rates['source_proposal_frame_equivalents'] += mass
            if net > 0:
                rates['oracle_profitable_source_link_equivalents'] += net
                counts['profitable_source_groups'] += 1
            if net < 0:
                rates['raw_source_loss_link_equivalents'] -= net
                counts['harmful_source_groups'] += 1
            if expected[1] > cutoff[1]:
                counts['groups_passing_source_margin'] += 1
                if not accepted[1]:
                    counts['groups_vetoed_by_atomic_state_check'] += 1
            counts['groups_accepted'] += int(accepted[1])
    return {'counts': dict(counts), 'weighted_outcomes': dict(rates),
            'gate_expected_source_quantiles': np.quantile(predicted_source_deltas, [0., .5, .9, .99, 1.]).tolist()
            if predicted_source_deltas else []}


def main():
    cli = ArgumentParser(description=__doc__)
    for n in ('archive', 'weights', 'cache', 'output'):
        cli.add_argument('--'+n, type=Path, required=True)
    args = cli.parse_args()
    (assets, ranker, gate), freeze = fixed_inputs()
    corpus, vectors, lock, _ = previous.load_inputs(args)
    split = previous.lock_split(lock)
    locked = data.intake.read(PREVIOUS/'split.json')
    if locked != split:
        raise ValueError('The ranking, calibration and selection dialogues changed')
    results = {}
    for phase in ('gate_fit', 'select'):
        rows = previous.run_cases(corpus, vectors, split['roster'][phase], assets)
        results[phase] = diagnose(rows, assets, ranker, gate, freeze['thresholds'])
    atomic_json(args.output/'old-source-diagnosis.json', {'stage': 'inner_old_gate_forensics', 'splits': results,
                'source_cutoff': freeze['thresholds'][1], 'prior_model': freeze['model_sha'],
                'definition': 'Both the true and locked source have the named slot, only the true source matches its official explicit cue.'})
    print(results, flush=True)


if __name__ == '__main__':
    main()
