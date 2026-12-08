"""Diagnose the native Frames reader on splits carved from its original training fold."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames as original
from . import edit_closure_frames_data as data
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native


SALT = 'editclosure-frames-internal-diagnostic-20261206'
FAMILY = data.FAMILY + 16
ROOT = data.RESULTS/'edit_closure_frames_20261206'
# A descriptive view of the travel constraints. The primary score still
# evaluates every field of the official active frame.
TRAVEL_FIVE = frozenset({'or_city', 'dst_city', 'str_date', 'budget', 'n_adults'})


def development_split(parent):
    ids = defaultdict(set)
    for key in parent['split_dialogues']['train']:
        fold = int(sha256(f'{SALT}/{key}'.encode()).hexdigest(), 16) % 10
        ids['fit' if fold < 6 else 'dev' if fold < 8 else 'confirm'].add(key)
    outside = set(parent['split_dialogues']['test'])
    if set().union(*ids.values()) & outside:
        raise ValueError('Original held-out conversations must remain sealed')
    subsets = {p: [r for r in parent['roster']['train'] if r[0] in group] for p, group in ids.items()}
    return {'stage': 'frames_inner_development_locked', 'salt': SALT, 'parent': sha(ROOT/'roster-lock.json'),
            'families': FAMILY, 'budget': 1, 'noise_rate': .25,
            'roster': subsets, 'dialogues': {p: sorted(group) for p, group in ids.items()},
            'external_holdout_dialogues': len(outside), 'mpnet': data.mpnet.FILES}


def score_config(lock, phase):
    return {'roster': {'train': lock['roster']['fit'], 'test': lock['roster'][phase]},
            'split_dialogues': {'train': lock['dialogues']['fit'], 'test': lock['dialogues'][phase]},
            'family': FAMILY, 'bootstrap_draws': 500_000}


def coverage(pool, state, source=None):
    slots = pool.keys() | state.keys()
    missing = {s for s in slots if not any(o.value == state.get(s, native.EMPTY) for o in pool.get(s, ()))
               and (s in state or s in pool)}
    if missing:
        return missing, False
    eligible = None
    for s, options in pool.items():
        good = [o for o in options if o.value == state.get(s, native.EMPTY)]
        if any(not o.frame for o in good):
            continue
        frames = {o.frame for o in good}
        eligible = frames if eligible is None else eligible & frames
    return missing, eligible is None or bool(eligible if source is None else eligible & {source})


def upper_bound(public, snapshots, row, vocab, model):
    chosen = native.query(public)
    clean = native.read_log(snapshots, chosen)
    gold, refs = native.target(row, public)
    focus = refs[0] if len(refs) == 1 and refs[0] and public.links[0].action == 'switch_frame' else None
    base = models.prior_options(public, vocab)
    pool = models.slot_pool(base, chosen, clean)
    no_read, _ = coverage(base, gold)
    missing, common = coverage(pool, gold)
    _, common_source = coverage(pool, gold, focus)
    any_one = not missing
    if not any_one and not no_read:
        any_one = any(
            any(o.value == gold.get(q[1], native.EMPTY)
                for o in models.slot_pool({q[1]: base[q[1]]} if q[1] in base else {},
                                          q, native.read_log(snapshots, q))[q[1]])
            for q in public.menu if q != chosen
        )
    if not any_one and len(no_read) == 1:
        required, = no_read
        if required in gold:
            any_one = any(native.read_log(snapshots, q) == gold[required] for q in public.menu if q[1] == required)
    bank = {f['frame_id']: native.info(f['info']) for f in snapshots}
    augmented = replace(public, bank=bank)
    full_pool = models.slot_pool(models.prior_options(augmented, vocab), chosen, clean)
    full_missing, full_common = coverage(full_pool, gold)
    ordinary = models.table(public, base, chosen, clean, model.slot, model.link)
    _, refs_closed = models.decode(public, ordinary, rules=True, closed=True)
    _, refs_independent = models.decode(public, ordinary, rules=True, closed=False)
    _, from_full = models.decode(augmented, models.table(augmented, models.prior_options(augmented, vocab),
                                                        chosen, clean, model.slot, model.link), rules=True, closed=False)
    guess, _ = models.decode(public, models.table(public, base, chosen, None, model.slot, model.link),
                             rules=True, closed=True)
    no_read_state = {s: o.value for s, o in guess.items() if o.value}
    observed, _ = models.decode(public, ordinary, rules=True, closed=True)
    predicted = {s: o.value for s, o in observed.items() if o.value}
    # Extra witnesses identify whether omissions are already available in raw
    # public text or only in unobserved, earlier oracle state.
    latest = public.text + ' ' + public.previous_text
    visible = set()
    for s in missing & gold.keys():
        for token in gold[s]:
            _, value = json.loads(token)
            if isinstance(value, str) and len(value) >= 3 and value in latest:
                visible.add(s)
    errors = {s for s in predicted.keys() | gold.keys() if predicted.get(s) != gold.get(s)}
    src = lambda p: sum(y != 0 and y == x for x, y in zip(p, refs, strict=True))
    return {'state': {'no_read': no_read_state == gold, 'clean_read': predicted == gold,
                      'five_without_read': all(gold.get(s) == no_read_state.get(s) for s in TRAVEL_FIVE),
                      'five_clean_read': all(gold.get(s) == predicted.get(s) for s in TRAVEL_FIVE),
                      'pool_without_read': not no_read, 'pool_selected_clean': not missing,
                      'oracle_one_read': any_one, 'pool_perfect_history': not full_missing,
                      'common_parent_ceiling': common, 'common_parent_with_gold_switch': common_source,
                      'common_parent_perfect_history': full_common},
            'sources': {'denominator': sum(y != 0 for y in refs), 'closed': src(refs_closed),
                        'independent': src(refs_independent), 'independent_perfect_history': src(from_full)},
            'missing': sorted(missing), 'visible_missing': sorted(visible), 'perfect_history_still_missing': sorted(full_missing),
            'state_errors': sorted(errors), 'switch_cases': int(focus is not None)}


def upper_summary(inputs, vocab, model):
    counts, sources, missing, remaining, visible, errors = (Counter() for _ in range(6))
    n, switch = 0, 0
    for public, snapshots, turn in inputs:
        r = upper_bound(public, snapshots, turn, vocab, model)
        counts.update(r['state'])
        sources.update(r['sources'])
        missing.update(r['missing'])
        remaining.update(r['perfect_history_still_missing'])
        visible.update(r['visible_missing'])
        errors.update(r['state_errors'])
        n += 1
        switch += r['switch_cases']
    return {'frames': n, 'switch_cases': switch, 'state_count': dict(counts),
            'source_count': dict(sources), 'missing_slots': dict(missing.most_common()),
            'missing_when_history_perfect': dict(remaining.most_common()),
            'missing_visible_text': dict(visible.most_common()), 'state_error_slots': dict(errors.most_common())}


def matched(inputs, model, vocabulary, config, tally=original.tally):
    records = [tally(public, snapshots, row, vocabulary, model) for public, snapshots, row in inputs]
    return original.score(records, config), records


def write_records(path, records):
    with atomic_binary(path, replace=False) as stream:
        stream.write(gzip.compress(json.dumps(records, separators=(',', ':'), allow_nan=False).encode(), mtime=0))


def main():
    cli = ArgumentParser(description=__doc__)
    for n in ('archive', 'weights', 'cache', 'output'):
        cli.add_argument('--'+n, type=Path, required=True)
    args = cli.parse_args()
    parent = data.intake.read(ROOT/'roster-lock.json')
    locked = development_split(parent)
    lock_path = args.output/'inner-lock.json'
    if lock_path.exists():
        if data.intake.read(lock_path) != locked:
            raise ValueError('The internal partitions changed')
    else:
        atomic_json(lock_path, locked)
    print('Inner split', {s: (len(locked['dialogues'][s]), len(rows)) for s, rows in locked['roster'].items()},
          flush=True)
    conv = data.original(args.archive)
    vectors, fingerprint = data.encode_public(conv, parent, args.weights, args.cache)
    old = data.intake.read(ROOT/'encoder-receipt.json')
    if fingerprint != old['text_sha256'] or sha(args.cache/'dstc9-250.npz') != old['features_sha256']:
        raise ValueError('Frozen MPNet cache does not match the original public input')
    training_ids = set(parent['split_dialogues']['train'])
    conv = {key: value for key, value in conv.items() if key in training_ids}
    vectors = {key: value for key, value in vectors.items() if key[0] in training_ids}
    base_config = score_config(locked, 'dev')
    diagnostics = args.output/'original-fit'
    fit_args = SimpleNamespace(output=diagnostics)
    atomic_json(diagnostics/'roster-lock.json', {**base_config, 'inner_lock': sha(lock_path)})
    model, vocab = original.fits(fit_args, conv, base_config, vectors)
    with atomic_binary(diagnostics/'heads.joblib', replace=False) as f:
        joblib.dump((model, vocab), f, compress=3)
    print('Fitted original heads. Running internal diagnostics.', flush=True)
    dev = list(native.observations(conv, locked['roster']['dev'], vectors))
    receipt = upper_summary(dev, vocab, model)
    atomic_json(args.output/'upper-bounds.json', receipt)
    scores, rows = matched(dev, model, vocab, base_config)
    atomic_json(args.output/'original-dev-scores.json', scores)
    write_records(args.output/'original-dev-paired.json.gz', rows)


if __name__ == '__main__':
    main()
