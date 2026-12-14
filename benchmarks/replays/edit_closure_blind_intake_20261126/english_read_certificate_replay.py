"""Screen public one-read state dominance on the frozen English train roster."""

from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_english_read_certificate as certificate
from benchmarks import edit_closure_english_output_support as support
from experiments.io import atomic_json, sha
from . import english_read_dominance_replay as replay


MODES = ('nominated_clean', 'allow_unknown_incumbent')


def inspect(frame, prefix, section, messages, models, decoder, catalog, saved):
    case = frame.case
    fields = case.fields
    request = replay.current.recovery.route_request(prefix, messages, case.turn)
    allowed = support.allowed(prefix, fields, models.route[0], models.catalog, request)[support.MODES[-1]]
    row = {'key': (case.dialogue, case.turn), 'endpoints': sum(s >= 0 for s in case.sources),
           'public_eligible': dict.fromkeys(MODES, False), 'switched': dict.fromkeys(MODES, False)}
    if not allowed:
        return row
    proof = replay.confirmations.public_confirmations(prefix, fields, catalog)
    strong = {q: proof[address].name for q, address in enumerate(fields) if address in proof}
    nominated = replay.prior.proposals(prefix, fields, messages, models)
    names = {q: proposed or strong[q] for q, proposed in enumerate(nominated)
             if (proposed is not None or q in strong) and (q not in strong or proposed in (None, strong[q]))}
    if not names:
        return row

    public = decoder.public_frame(frame)
    context = replay.PREV.COMBO.context(public, prefix, section, models)
    seed = context[-1]['frozen']
    incumbent, edits = decoder.prepare(public, prefix, section, messages, seed, models)
    row['original_seed'] = fields[seed]
    if saved is not None and list(fields[incumbent]) != saved['read']:
        raise ValueError(f'The original address changed at {row["key"]}')
    candidates = sorted(names.keys() - {incumbent})
    if not candidates:
        return row
    known = incumbent in names
    row['public_eligible'].update(nominated_clean=known, allow_unknown_incumbent=True)

    simulated, laws = {}, {}
    for q in (incumbent, *candidates):
        address = fields[q]
        alphabet = public.case.priors[address][0]
        # A placeholder in the original alphabet produces the entire law
        # without selecting or querying the hidden incumbent value.
        value = names.get(q, alphabet[0])
        args = public, prefix, section, messages, q, context, models, edits
        label = replay.prior.replay.add_label(public, address, value)
        simulated[q] = replay.table(label, *args)
        laws[q] = replay.policy.Law.from_table(simulated[q], alphabet, value)
    possible = {laws[incumbent].nominal} if known else set(simulated[incumbent].values())
    best, bound = incumbent, Fraction(0)
    for q in candidates:
        gain = certificate.certify(laws[incumbent], laws[q], possible, allowed)
        if gain > bound:
            best, bound = q, gain
    if best == incumbent:
        return row

    # Real historical values and labels enter only after selecting one index.
    results, actual = {}, {}
    for q in (incumbent, best):
        address = fields[q]
        values = replay.table(frame, public, prefix, section, messages, q, context, models, edits)
        if any(values[v] != simulated[q][v] for v in case.priors[address][0]):
            raise ValueError(f'Public simulation differs on an original noise response at {row["key"]}/{address}')
        clean, noisy = replay.points(values, case, address)
        results[q] = {'read': address, 'clean': clean, 'noisy': noisy}
        actual[q] = values[case.hidden[address]]
    if saved is not None:
        np.testing.assert_allclose(results[incumbent]['noisy'], saved['candidate'], atol=replay.EPS, rtol=0.)
    row.update(fixed=results[incumbent], predicted_gain=float(bound),
               clean_support_violations=[actual[incumbent] not in possible, actual[best] != laws[best].nominal],
               gold_support_violation=any(all(v in ref for v, ref in zip(state, case.reference, strict=True))
                                          and not support.compatible(state, allowed)
                                          for state in laws[incumbent].uniform_states.keys() |
                                          laws[best].uniform_states.keys() | {v[0] for v in actual.values()}))
    row['updates'] = {m: results[best] for m, eligible in row['public_eligible'].items() if eligible}
    row['switched'].update(dict.fromkeys(row['updates'], True))
    return row


def partition(paths, split, models, decoder, catalog, archive=None):
    source = replay.RUN.intake.read_english(paths.data/f'{split}.json.zip', f'{split}.json')
    parser, _, _, selector, reader = models.fitted[:5]
    groups = {}
    pinned = {tuple(r['key']): r['fields'][r['controls']['frozen']]
              for r in joblib.load(paths.reference)['rows']['train']} if split == 'train' else {}
    for _, section, raw, frames in replay.JOIN.old.partitions(paths, split, parser, selector, reader['vectorizer']):
        known = {tuple(r['key']): r for r in archive[section]['records']} if archive else {}
        by_id = {d['dialogue_id']: d for d in raw}
        rows = []
        for frame in frames:
            key = d, t = frame.case.dialogue, frame.case.turn
            prefix = replay.JOIN.visible_prefix(by_id[d], t)
            messages = source[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            row = inspect(frame, prefix, section, messages, models, decoder, catalog, known.pop(key) if archive else None)
            if split == 'train':
                seed = tuple(pinned.pop(key))
                if 'original_seed' in row and row['original_seed'] != seed:
                    raise ValueError(f'The training address menu or seed changed at {key}')
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(frames):
                print(split, section, len(rows), '/', len(frames), flush=True)
        if known:
            raise ValueError('The original development roster changed')
        groups[section] = rows
    if pinned or (split == 'train' and (set(groups) != {'ordinary'} or len(groups['ordinary']) != 1834)):
        raise ValueError('The training replay did not cover its original 1,834 frames')
    return groups


def effects(rows, mode):
    result = replay.effects(rows, mode)
    switches = [x for x in rows if x['switched'][mode]]
    return {**result, 'incumbent_clean_uncovered': sum(x['clean_support_violations'][0] for x in switches),
            'alternate_clean_mismatch': sum(x['clean_support_violations'][1] for x in switches),
            'gold_support_mismatch': sum(x['gold_support_violation'] for x in switches)}


def comparisons(rows, archived, family):
    base = {tuple(r['key']): r for r in archived}
    result = {}
    for mode in MODES:
        scores = []
        for row in rows:
            old = base[row['key']]
            fixed = old['candidate']
            trial = row.get('updates', {}).get(mode, {}).get('noisy', fixed)
            scores.append([trial, fixed, *(old['controls'][m] for m in replay.PREV.CONTROLS)])
        result[mode] = {'effects': effects(rows, mode), 'comparison': replay.gate.comparisons(
            rows, np.asarray(scores), {'metrics': ['state', 'copy_source'], 'controls': replay.CONTROLS}, family)}
    return result


def run(paths):
    ids, models, catalog, decoder = replay.load(paths)
    parent = ids[replay.guard.RESPONSE_MODE]['freeze']
    cached = replay.load(paths, use_training_cache=True)[-1]
    rows = partition(paths, 'train', models, cached, catalog)['ordinary']
    train = {m: effects(rows, m) for m in MODES}
    risks = ('state_regressions', 'clean_regressions', 'copy_regressions', 'incumbent_clean_uncovered',
             'alternate_clean_mismatch', 'gold_support_mismatch')
    admitted = [m for m, x in train.items() if x['state_gain_pp'] > replay.EPS and not any(x[k] for k in risks)]
    selected = max(admitted, key=lambda m: train[m]['state_gain_pp'], default=replay.BASE)
    paths.output.mkdir()
    records, lock = (paths.output/name for name in ('training.json', 'freeze.json'))
    atomic_json(records, {'records': rows})
    atomic_json(lock, {'stage': 'english_read_certificate_training', 'source': sha(__file__),
                       'policy': sha(certificate.__file__), 'support': sha(support.__file__), 'parent': parent,
                       'mpnet': models.fitted[0]['weight_sha'], 'read_budget': 1, 'training': sha(records),
                       'training_features': sha(replay.CACHED), 'selected': selected, 'effects': train})
    print('training', selected, train, flush=True)
    archive = replay.RUN.intake.read(replay.current.ENGLISH)
    if archive['freeze'] != parent:
        raise ValueError('The English development archive changed')
    dev = partition(paths, 'val', models, decoder, catalog, archive['groups'])
    family = replay.RUN.intake.read(replay.CACHED.with_name('english-read-dominance')/'alias-mass-development.json')['family']
    family += 2*len(replay.CONTROLS)*len(dev)*len(MODES)
    result = {s: comparisons(v, archive['groups'][s]['records'], family) for s, v in dev.items()}
    atomic_json(paths.output/'development.json', {'stage': 'english_read_certificate_archived_development',
                'freeze': sha(lock), 'archive': sha(replay.current.ENGLISH), 'family': family, 'groups': result, 'records': dev})
    print('development', {s: {m: x['effects'] for m, x in v.items()} for s, v in result.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    run(parser.parse_args())
