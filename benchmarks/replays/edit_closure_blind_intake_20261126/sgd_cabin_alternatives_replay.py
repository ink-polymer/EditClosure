"""Screen explicit cabin alternatives at the original legal read addresses."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_cabin_alternatives as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_confirmed_composition_replay as parent


ROOT, STUDY, REPLAY, CONTROL, PEERS, CHANNELS = (
    parent.ROOT, parent.STUDY, parent.REPLAY, parent.CONTROL, parent.PEERS, parent.CHANNELS,
)
PARENT = ROOT/'sgd-confirmed-composition-20261201'
ARM = parent.BOTH
MODES = policy.MODES


def replay_frame(dialogue, prefix, visible, rules, fixed, runtime, anchors, composed, history, chosen):
    dims, panels, _ = parent.revised_panels(prefix, visible, history, fixed, runtime, anchors, composed,
                                           ((), (), ()), chosen)
    grid = state_grid(dims)
    frozen = [np.asarray(anchors['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
    core, baseline = panels[parent.BASE], panels[CONTROL]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    compile_extra = parent.pet.binding.previous.policy.compose
    tables, changed = {CONTROL: baseline}, {}
    for mode, claims in rules.items():
        if not claims:
            continue
        claim, = claims
        out = [compile_extra(a, b, c, grid, paid, protected, claims)
               for a, b, c, (paid, _) in zip(frozen, core, baseline, history, strict=True)]
        for a, before, after, (paid, _) in zip(frozen, baseline, out, history, strict=True):
            edits = grid[before] != grid[after]
            if (edits[:, paid].any() or np.any(edits.sum(axis=1) != edits[:, claim.slot])
                    or ((grid[a] != grid[after]).sum(axis=1) > 2).any()
                    or any(np.any(edits[:, i] & (grid[after][:, i] != v)) for i, v in protected.items())):
                raise ValueError('A cabin alternative violated the closed write budget')
        tables[mode] = out
        changed[mode] = sum(int(np.count_nonzero(x != y)) for x, y in zip(baseline, out, strict=True))
    # Factual call replies and gold states only enter scoring after the branch tables are built.
    target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)
    scores = {mode: [STUDY.ORIG.score(x, gold, v-2) for x, v in zip(panel, actual, strict=True)]
              for mode, panel in tables.items()}
    evidence = {mode: {'stamp': claims[0].stamp, 'supports_reference': bool(target[claims[0].slot] == claims[0].value),
                       'changed_branches': changed[mode]} for mode, claims in rules.items() if claims}
    return scores, evidence


def sweep(data, phase, fixed, runtime):
    archive, digest = parent.pet.load(PARENT, phase)
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input(phase)
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        before = archive.pop(key)
        history, chosen = before['history'], before['choices'][ARM]
        if history != [[i, meta[0]] for i, meta in prefix.anchors]:
            raise ValueError('A historical read address changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        rules = policy.proposals(visible, prefix.turn, history)
        if rules != policy.proposals(dialogue, prefix.turn, history):
            raise ValueError('A proposed cabin choice used protected information')
        scores = dict.fromkeys((CONTROL, *MODES), before['scores'][ARM])
        claims = {}
        if any(rules.values()):
            updated, claims = replay_frame(dialogue, prefix, visible, rules, fixed, runtime, anchors[key],
                                          composed[key], history, chosen)
            if updated[CONTROL] != scores[CONTROL]:
                raise ValueError('Archived scores changed while rebuilding a touched frame')
            scores.update(updated)
        rows.append({'key': before['key'], 'history': history, 'scores': scores, 'choices': dict.fromkeys(scores, chosen),
                     'peers': before['peers'], 'endpoints': 0, 'claims': claims})
    if archive:
        raise ValueError('The original roster changed')
    return rows, digest


def summarize(rows):
    score = REPLAY.parent.scores
    summary = {}
    for m in MODES:
        delta = {n: score(rows, m, n)-score(rows, CONTROL, n) for n in CHANNELS}
        evidence = [r['claims'][m] for r in rows if m in r['claims']]
        summary[m] = {'claims': len(evidence), 'reference_matches': sum(v['supports_reference'] for v in evidence),
                      'changed_branches': sum(v['changed_branches'] for v in evidence),
                      'repair_frames': [r['key'] for r, gain in zip(rows, delta['clean'], strict=True) if gain > 0],
                      'regression_frames': [r['key'] for r, gain in zip(rows, delta['clean'], strict=True) if gain < 0],
                      'all_address_clean_regressions': sum(sum(a[0] < b[0] for a, b in
                        zip(r['scores'][m], r['scores'][CONTROL], strict=True)) for r in rows),
                      'delta_pp': {n: 100.*float(d.mean()) for n, d in delta.items()}}
    return summary


def run(data, output):
    gate = parent.pet.JOINT.budget.gate
    runtime = gate.pinned_protocol(sgd_candidate='offer_binding')['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, assets, dev_digest = STUDY.AUDIT.load_run(data)
    output.mkdir()
    train, receipt = sweep(data, 'training', fixed, runtime)
    summary, folds = summarize(train), []
    for fold in cuts['folds']:
        group = [r for r in train if r['key'][1] in fold['services']]
        if len(group) != fold['original_frames']:
            raise ValueError('A training service fold changed')
        folds.append(summarize(group))
    passing = [m for m, v in summary.items() if v['repair_frames'] and not v['regression_frames']
               and not v['all_address_clean_regressions'] and v['delta_pp']['iid25'] > parent.EPS
               and all(f[m]['delta_pp']['iid25'] >= -parent.EPS for f in folds)]
    selected = max(passing, key=lambda m: summary[m]['delta_pp']['iid25'], default=None)
    trace, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(trace, train)
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'reader_assets': assets,
                         'prior_training': receipt, 'read_budget': 1, 'trace': sha(trace), 'admitted': passing,
                         'selected': selected, 'training': summary, 'folds': folds})
    print('Training admission', passing, flush=True)

    dev, receipt = sweep(data, 'development', fixed, runtime)
    groups = {'all': dev, 'unseen_services': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    family_parent = PARENT/'development.json'
    family = STUDY.AUDIT.read(family_parent)['family']+len(MODES)*len(CHANNELS)*(1+len(PEERS))*len(groups)
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    atomic_json(output/'development.json', {'source': sha(__file__), 'stage': 'previously_used_development',
        'prior_development': receipt, 'read_budget': 1, 'original_development': dev_digest, 'freeze': sha(freeze),
        'trace': sha(trace), 'family': family, 'family_parent': sha(family_parent),
        'summaries': {k: summarize(v) for k, v in groups.items()},
        'comparisons': {k: {m: parent.contrasts(v, m, family) for m in MODES} for k, v in groups.items()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
