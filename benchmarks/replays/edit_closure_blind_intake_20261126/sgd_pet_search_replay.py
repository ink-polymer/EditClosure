"""Evaluate scoped pet requests and existing SGD repairs at fixed read addresses."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_pet_search as policy
from experiments.io import atomic_json, sha
from . import sgd_count_binding_replay as binding
from . import sgd_public_role_ablation_replay as role


ROOT, STUDY, REPLAY, BASE, PEERS, CHANNELS = (
    role.ROOT, role.STUDY, role.REPLAY, role.BASE, role.PEERS, role.CHANNELS,
)
JOINT = role.audited.joint
PARENT = ROOT/'sgd-count-binding-20261201'
FROZEN = ROOT/'sgd-public-role-ablation-20261201'
COMPOSITE = 'archived_composite'
QUESTION = 'composite_with_personal_question'
SCOPED = 'composite_with_scoped_question'
ALONE = 'scoped_question_only'
ARMS = (COMPOSITE, QUESTION, SCOPED, ALONE)


def load(parent, phase):
    trace = parent/f'{phase}.jsonl.gz'
    stamp = STUDY.AUDIT.read(parent/('freeze.json' if phase == 'training' else 'development.json'))
    if stamp['trace'] != sha(trace):
        raise ValueError('A source replay ledger changed')
    return {tuple(row['key']): row for row in binding.previous.checks.load(trace)}, stamp['trace']


def score_claims(dialogue, prefix, visible, history, edits, fixed, runtime, anchors, composed):
    public = replace(prefix, fields=(), reference=())
    grid, dims, frozen, core, active, protected = binding.rebuild(
        visible, public, history, fixed, runtime, anchors, composed)
    count_edits = tuple(e for edits in binding.policy.proposals(visible, prefix.turn, history).values() for e in edits)
    compile_extra = binding.previous.policy.compose
    composite = [compile_extra(a, b, c, grid, paid, protected, count_edits)
                 for a, b, c, (paid, _) in zip(frozen, core, active, history, strict=True)]
    panels = {BASE: core, COMPOSITE: composite}
    changes = {}
    for mode, claims in edits.items():
        start = core if mode == ALONE else composite
        tables = [compile_extra(a, b, c, grid, paid, protected, claims)
                  for a, b, c, (paid, _) in zip(frozen, core, start, history, strict=True)]
        count = 0
        for anchor, before, after, (paid, _) in zip(frozen, start, tables, history, strict=True):
            changed = grid[before] != grid[after]
            slot = claims[0].slot
            if (changed[:, paid].any() or np.any(changed.sum(axis=1) != changed[:, slot])
                    or ((grid[anchor] != grid[after]).sum(axis=1) > 2).any()
                    or any(np.any(changed[:, i] & (grid[after][:, i] != v)) for i, v in protected.items())):
                raise ValueError('A pet request exceeded the one-read closure')
            count += int(changed[:, slot].sum())
        panels[mode], changes[mode] = tables, count
    # Reference targets and actual payloads are used only after compiling all response branches.
    target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)
    scores = {m: [STUDY.ORIG.score(table, gold, v-2) for table, v in zip(tables, actual, strict=True)]
              for m, tables in panels.items()}
    evidence = {m: {'matches': target[rules[0].slot] == rules[0].value, 'branches': changes[m]}
                for m, rules in edits.items()}
    return scores, evidence


def sweep(data, phase, fixed, runtime):
    archived, parent_digest = load(PARENT, phase)
    frozen, frozen_digest = load(FROZEN, phase)
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input(phase)
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old, parent = frozen.pop(key), archived.pop(key)
        history, chosen = old['history'], old['choices'][BASE]
        if (history != [[i, item[0]] for i, item in prefix.anchors]
                or parent['history'] != history or old['peers'] != parent['peers']):
            raise ValueError('The shared legal menu or peer choices changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        personal, scoped = policy.proposals(visible, prefix.turn, history)
        if (personal, scoped) != policy.proposals(dialogue, prefix.turn, history):
            raise ValueError('A pet request depended on hidden or future information')
        scores = {BASE: old['scores'][BASE], **dict.fromkeys((COMPOSITE, QUESTION, SCOPED), parent['scores']['combined']),
                  ALONE: old['scores'][BASE]}
        edits = {arm: claims for arm, claims in ((QUESTION, personal), (SCOPED, scoped), (ALONE, scoped)) if claims}
        evidence = {}
        if edits:
            checked, evidence = score_claims(dialogue, prefix, visible, history, edits,
                                             fixed, runtime, anchors[key], composed[key])
            if any(checked[m] != scores[m] for m in (BASE, COMPOSITE)):
                raise ValueError('Archived responses failed to reproduce on a claimed frame')
            scores.update(checked)
        rows.append({'key': key, 'history': history, 'peers': old['peers'], 'endpoints': 0,
                     'choices': dict.fromkeys(scores, chosen), 'scores': scores, 'evidence': evidence})
    if archived or frozen:
        raise ValueError('A frozen frame was omitted')
    return rows, {'quantity_composite': parent_digest, 'original': frozen_digest}


def summarize(rows, top_two=()):
    score = REPLAY.parent.scores
    result = {}
    for arm in ARMS:
        evidence = [r['evidence'][arm] for r in rows if arm in r['evidence']]
        clean = score(rows, arm, 'clean')
        result[arm] = {**REPLAY.parent.effects(rows, arm), 'pet_claims': len(evidence),
                       'correct_claims': sum(e['matches'] for e in evidence),
                       'changed_pet_branches': sum(e['branches'] for e in evidence),
                       'top_two_repairs': [r['key'] for r, correct in zip(rows, clean, strict=True)
                                           if correct and tuple(r['key']) in top_two]}
    return result


def compare_with_composite(rows, arm, family):
    score = REPLAY.parent.scores
    return {noise: JOINT.budget.gate.comparisons(
        rows, np.column_stack([score(rows, m, noise) for m in (arm, COMPOSITE)])[:, :, None],
        {'metrics': ['state'], 'controls': (COMPOSITE,)}, family)['state']['comparisons'][COMPOSITE] for noise in CHANNELS}


def run(data, output):
    protocol = JOINT.budget.gate.pinned_protocol(sgd_candidate='offer_binding')['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, dev_digest = STUDY.AUDIT.load_run(data)
    output.mkdir()
    train, sources = sweep(data, 'training', fixed, runtime)
    total, folds = summarize(train), []
    for fold in cuts['folds']:
        subset = [row for row in train if row['key'][1] in fold['services']]
        if len(subset) != fold['original_frames']:
            raise ValueError('An original training service fold changed')
        folds.append(summarize(subset))
    passed = [m for m, report in total.items() if report['clean_repairs'] and not report['all_address_clean_regressions']
              and report['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(passed, key=lambda m: total[m]['delta_pp']['iid25'], default=None)
    trace, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(trace, train)
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'source_ledgers': sources,
                         'reader_assets': assets, 'trace': sha(trace), 'read_budget': 1,
                         'admitted_by_training_screen': passed, 'selected_by_training_screen': selected,
                         'training': total, 'folds': folds})
    print('Training screen', selected, {m: (v['clean_repairs'], v['clean_regressions']) for m, v in total.items()},
          flush=True)

    dev, sources = sweep(data, 'development', fixed, runtime)
    previous = STUDY.AUDIT.read(FROZEN/'verification.json')
    top_two = {tuple(k) for k in previous['development_coverage_strata']['available_in_original_top_two']['keys']}
    views = {'all': dev, 'unseen_services': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    family = previous['family'] + len(views)*len(CHANNELS)*(len(ARMS)*(1+len(PEERS))+2)
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    atomic_json(output/'development.json', {'stage': 'previously_used_development', 'source_ledgers': sources,
        'freeze': sha(freeze), 'trace': sha(trace), 'read_budget': 1, 'original_development': dev_digest,
        'family': family, 'family_parent': sha(FROZEN/'verification.json'),
        'summaries': {name: summarize(rows, top_two) for name, rows in views.items()},
        'comparisons': {name: {m: JOINT.compare(rows, m, family) for m in ARMS} for name, rows in views.items()},
        'against_archived_composite': {name: {m: compare_with_composite(rows, m, family) for m in (QUESTION, SCOPED)}
                                       for name, rows in views.items()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
