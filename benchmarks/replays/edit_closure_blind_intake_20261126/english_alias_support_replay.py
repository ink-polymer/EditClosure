"""Verify a conservative alias veto against the frozen set of possible switches."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_english_alias_support as aliases
from benchmarks import edit_closure_english_output_support as support
from benchmarks.edit_closure_entities import SLOTS, canonical
from experiments.io import atomic_json, sha
from . import english_read_certificate_replay as old


replay = old.replay
PARENT = artifact_path(__file__).with_name('english-read-certificate')
PROPOSED = 'allow_unknown_incumbent'


def audit(frame, prefix, section, messages, models, decoder, catalog, baseline):
    case = frame.case
    fields = case.fields
    request = replay.current.recovery.route_request(prefix, messages, case.turn)
    allowed = support.allowed(prefix, fields, models.route[0], models.catalog, request)[support.MODES[-1]]
    proof = replay.confirmations.public_confirmations(prefix, fields, catalog)
    strong = {q: proof[address].name for q, address in enumerate(fields) if address in proof}
    nominated = replay.prior.proposals(prefix, fields, messages, models)
    names = {q: proposed or strong[q] for q, proposed in enumerate(nominated)
             if (proposed is not None or q in strong) and (q not in strong or proposed in (None, strong[q]))}
    public = decoder.public_frame(frame)
    context = replay.PREV.COMBO.context(public, prefix, section, models)
    seed = context[-1]['frozen']
    incumbent, edits = decoder.prepare(public, prefix, section, messages, seed, models)
    if tuple(baseline['original_seed']) != fields[seed] or tuple(baseline['fixed']['read']) != fields[incumbent]:
        raise ValueError('The prior English address selection changed')
    tables, laws = {}, {}
    for q in sorted({incumbent, *names}):
        address = fields[q]
        alphabet = public.case.priors[address][0]
        nominated_value = names.get(q, alphabet[0])
        simulated = replay.prior.replay.add_label(public, address, nominated_value)
        tables[q] = replay.table(simulated, public, prefix, section, messages, q, context, models, edits)
        laws[q] = replay.policy.Law.from_table(tables[q], alphabet, nominated_value)
    clean = {laws[incumbent].nominal} if incumbent in names else set(tables[incumbent].values())
    prior = {q: old.certificate.certify(laws[incumbent], laws[q], clean, allowed) for q in sorted(names.keys() - {incumbent})}
    q = max(prior, key=prior.get)
    if (prior[q] <= 0 or float(prior[q]) != baseline['predicted_gain']
            or tuple(baseline['updates'][PROPOSED]['read']) != fields[q]):
        raise ValueError('Could not reproduce the original public switch')
    before, after = laws[incumbent], laws[q]
    states = before.uniform_states.keys() | after.uniform_states.keys() | {after.nominal[0], *(v for v, _ in clean)}
    enlarged = [aliases.broaden(allowed, states, prefix), aliases.broaden(allowed, states, prefix, protect_public_venues=True)]
    scope = dict(zip(aliases.MODES, (*enlarged, enlarged[1]), strict=True))
    line = canonical(next(text for t, _, text in prefix if t == fields[q][1]))
    alternate_clean = {after.nominal} | {outcome for name, outcome in tables[q].items()
                                        if name not in aliases.NULLS and aliases.names.mentions(line, name)}
    possible = dict.fromkeys(aliases.MODES, {after.nominal})
    possible[aliases.MODES[-1]] = alternate_clean
    switch = {m: aliases.permits_switch(before, after, clean, allowed, scope[m], possible[m]) for m in aliases.MODES}

    # Recompute factual payoffs and violations after fixing every public veto.
    factual = {}
    for i in (incumbent, q):
        address = fields[i]
        values = replay.table(frame, public, prefix, section, messages, i, context, models, edits)
        if any(values[y] != tables[i][y] for y in case.priors[address][0]):
            raise ValueError('The public response branches differ from factual replay')
        score = baseline['fixed'] if i == incumbent else baseline['updates'][PROPOSED]
        hit, noisy = replay.points(values, case, address)
        np.testing.assert_allclose(noisy, score['noisy'], atol=replay.EPS, rtol=0.)
        if list(hit) != score['clean']:
            raise ValueError('The factual score changed')
        factual[i] = values[case.hidden[address]]
    gold_states = {s for s in states | {x[0] for x in factual.values()}
                   if all(v in ref for v, ref in zip(s, case.reference, strict=True))}
    checks = {m: {'accept': keep, 'uncovered_incumbent': factual[incumbent] not in clean,
                  'uncovered_alternative': factual[q] not in possible[m],
                  'uncovered_gold': any(not support.compatible(s, scope[m]) for s in gold_states),
                  'additional_names': {SLOTS[i]: sorted(v - allowed[i]) for i, v in scope[m].items() if v - allowed[i]}}
              for m, keep in switch.items()}
    omitted = {SLOTS[i]: sorted({canonical(s[i]) for s in gold_states} - names) for i, names in allowed.items()}
    return {'checks': checks, 'original_nomination': names[q], 'alternate_clean_outputs': len(alternate_clean),
            'omitted_gold_names': {slot: v for slot, v in omitted.items() if v}}


def partition(paths, split, models, decoder, catalog, by_section):
    source = replay.RUN.intake.read_english(paths.data/f'{split}.json.zip', f'{split}.json')
    parser, _, _, selector, reader = models.fitted[:5]
    report = {}
    for _, section, raw, frames in replay.JOIN.old.partitions(paths, split, parser, selector, reader['vectorizer']):
        original = by_section[section]
        keys = {(f.case.dialogue, f.case.turn) for f in frames}
        if keys != {tuple(r['key']) for r in original} or len(keys) != len(original) or len(keys) != len(frames):
            raise ValueError('The complete train or development roster changed')
        candidates = {tuple(r['key']): r for r in original if r['switched'][PROPOSED]}
        by_id = {d['dialogue_id']: d for d in raw}
        checked = {}
        for frame in frames:
            key = d, t = frame.case.dialogue, frame.case.turn
            if key in candidates:
                prefix = replay.JOIN.visible_prefix(by_id[d], t)
                messages = source[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
                checked[key] = audit(frame, prefix, section, messages, models, decoder, catalog, candidates.pop(key))
        if candidates:
            raise ValueError('The alias audit did not cover every originally selected switch')
        report[section] = [{**row, **checked.get(tuple(row['key']), {})} for row in original]
    return report


def effects(rows, mode):
    screened = [{**r, 'switched': {mode: r.get('checks', {}).get(mode, {}).get('accept', False)},
                 'public_eligible': {mode: r['switched'][PROPOSED]},
                 'updates': {mode: r['updates'][PROPOSED]} if r['switched'][PROPOSED] else {}} for r in rows]
    kept = [r for r in screened if r['switched'][mode]]
    return {**replay.effects(screened, mode), **{k: sum(r['checks'][mode][k] for r in kept)
                                              for k in ('uncovered_incumbent', 'uncovered_alternative', 'uncovered_gold')}}


def run(paths):
    receipt = replay.RUN.intake.read(PARENT/'freeze.json')
    train_path = PARENT/'training.json'
    if (receipt['training'] != sha(train_path) or receipt['source'] != sha(old.__file__)
            or receipt['policy'] != sha(old.certificate.__file__) or receipt['training_features'] != sha(replay.CACHED)
            or receipt['support'] != sha(support.__file__) or receipt['read_budget'] != 1):
        raise ValueError('The previous switch roster is no longer reproducible')
    ids, models, catalog, decoder = replay.load(paths)
    parent = ids[replay.guard.RESPONSE_MODE]['freeze']
    if parent != receipt['parent'] or models.fitted[0]['weight_sha'] != receipt['mpnet']:
        raise ValueError('The prior English decoder or MPNet changed')
    cached = replay.load(paths, use_training_cache=True)[-1]
    train = partition(paths, 'train', models, cached, catalog, {'ordinary': replay.RUN.intake.read(train_path)['records']})['ordinary']
    summary = {m: effects(train, m) for m in aliases.MODES}
    risks = ('state_regressions', 'clean_regressions', 'copy_regressions',
             'uncovered_incumbent', 'uncovered_alternative', 'uncovered_gold')
    admitted = [m for m, r in summary.items() if r['state_gain_pp'] > replay.EPS and not any(r[k] for k in risks)]
    selected = max(admitted, key=lambda m: summary[m]['state_gain_pp'], default=replay.BASE)
    paths.output.mkdir()
    trace, freeze = (paths.output/name for name in ('training.json', 'freeze.json'))
    atomic_json(trace, {'records': train})
    atomic_json(freeze, {'stage': 'english_alias_veto_training', 'source': sha(__file__), 'policy': sha(aliases.__file__),
                         'parent_freeze': sha(PARENT/'freeze.json'), 'training': sha(trace), 'mpnet': receipt['mpnet'],
                         'read_budget': 1, 'training_effects': summary, 'selected': selected})
    print('training', selected, summary, flush=True)

    dev_path = PARENT/'development.json'
    dev = replay.RUN.intake.read(dev_path)
    archive = replay.RUN.intake.read(replay.current.ENGLISH)
    if dev['freeze'] != sha(PARENT/'freeze.json') or dev['archive'] != sha(replay.current.ENGLISH) or archive['freeze'] != parent:
        raise ValueError('The old development evidence changed')
    groups = partition(paths, 'val', models, decoder, catalog, dev['records'])
    family = dev['family'] + 2*len(groups)*len(aliases.MODES)*len(replay.CONTROLS)
    reports = {}
    for section, rows in groups.items():
        values = {tuple(r['key']): r for r in archive['groups'][section]['records']}
        checks = {m: effects(rows, m) for m in aliases.MODES}
        bands = {}
        for mode in aliases.MODES:
            scores = []
            for row in rows:
                older = values[tuple(row['key'])]
                baseline = older['candidate']
                improved = (row['updates'][PROPOSED]['noisy'] if row.get('checks', {}).get(mode, {}).get('accept', False)
                            else baseline)
                scores.append([improved, baseline, *(older['controls'][k] for k in replay.PREV.CONTROLS)])
            rule = {'metrics': ['state', 'copy_source'], 'controls': replay.CONTROLS}
            bands[mode] = replay.gate.comparisons(rows, np.asarray(scores), rule, family)
        reports[section] = {'effects': checks, 'comparisons': bands, 'records': rows}
        print(section, checks, flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'english_alias_veto_archived_development', 'freeze': sha(freeze),
                'parent_development': sha(dev_path), 'baselines': sha(replay.current.ENGLISH), 'family': family, 'groups': reports})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'past', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
