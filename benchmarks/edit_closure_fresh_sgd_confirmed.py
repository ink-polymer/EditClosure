"""Replay the training-admitted closed SGD candidate on native dialogue inputs."""

from dataclasses import replace

import numpy as np

from experiments.io import sha
from . import edit_closure_fresh_sgd_replay as native
from . import edit_closure_sgd_confirmed_repairs as policy
from .edit_closure_holdout_intake import GROUPS, read


MODE = policy.MERGED
PREVIOUS = 'frozen_before_public_repairs'
FIXED = 'same_decoder_fixed_read'
OFFER = 'native_frozen_offer_binding'
SHARED = {m: 'screened_' + m for m in native.updates.PEERS}
CONTROLS = (PREVIOUS, FIXED, OFFER, *SHARED.values())
ADDRESS_REFERENCE = {PREVIOUS: 'candidate', FIXED: OFFER,
                     native.updates.OFFER_BINDING_REFERENCE: OFFER,
                     **{alias: method for method, alias in SHARED.items()}}


def frozen_recipe():
    # The archived implementation supplies the training witnesses and the same pure
    # prefix compiler. Inference only consumes the training receipts from those runs.
    from .results.edit_closure_blind_intake_20261126 import sgd_confirmed_repairs_replay as screened

    joint = screened.JOINT
    path = screened.FLIGHT.ROOT/'sgd-confirmed-repairs-20261202'/'freeze.json'
    recap_path = joint.RECENT/'freeze.json'
    freeze, recap = read(path), read(recap_path)
    configuration = joint.route.load_configuration()
    if (freeze['source'] != sha(screened.__file__) or freeze['policy'] != sha(policy.__file__)
            or freeze['original_decoder'] != sha(recap_path)
            or freeze['training_trace'] != sha(path.with_name('training.jsonl.gz'))
            or freeze['components'] != screened.component_receipts()
            or freeze['read_budget'] != 1 or freeze['selected'] != MODE or MODE not in freeze['admitted']
            or recap['selected'] not in recap['admitted'] or recap['read_budget'] != 1
            or recap['source'] != sha(joint.recap.__file__) or recap['policy'] != sha(joint.recap.recap.__file__)
            or recap['base'] != sha(joint.route.SOURCE/'freeze.json')):
        raise ValueError('The composed SGD candidate no longer matches its training freeze')
    summary = freeze['scores'][MODE]
    if (summary['clean_repairs'] <= 0 or summary['clean_regressions'] or summary['all_address_clean_regressions']
            or summary['iid25_gain_pp'] <= screened.replay.EPS or len(freeze['folds']) != 4
            or any(f[MODE]['iid25_gain_pp'] < -screened.replay.EPS for f in freeze['folds'])):
        raise ValueError('The composed SGD candidate did not pass the original training screen')
    receipt = {'implementation': sha(__file__), 'training_freeze': sha(path), 'parent': sha(recap_path),
               'source': sha(screened.__file__), 'policy': sha(policy.__file__),
               'prefix_compilers': {m.__name__: sha(m.__file__) for m in
                                    (joint, joint.route, joint.recap, joint.BASE.policy,
                                     joint.route.flight, joint.route.flight.original)},
               'read_budget': 1, 'mode': MODE, 'recap': recap['selected'], 'controls': list(CONTROLS)}
    return receipt, configuration, recap['selected']


def frame_tables(dialogue, prefix, history, models, configuration, recap_mode):
    from .results.edit_closure_blind_intake_20261126.sgd_confirmed_repairs_replay import BASE, JOINT

    runtime, selection, *_ = configuration
    visible = native.witness.shared.previous.masked(dialogue, prefix.turn)
    public = replace(prefix, fields=(), reference=())
    facts = JOINT.candidate_facts(dialogue, visible, public.turn, history, configuration, recap_mode)
    edits = policy.proposals(visible, public, history)
    if edits != policy.proposals(dialogue, public, history):
        raise ValueError('A confirmed repair depends on a masked value or later turn')
    incumbent, raw = BASE.REPLAY.parent.response_tables(visible, public, models.request, runtime, history)
    plan, grid, *_ = native.updates.COMPOSITION.public(visible, public, models.request, None)
    if plan['history'] != history:
        raise ValueError('The composed SGD candidate changed the legal history menu')
    dims = tuple(map(len, visible.domains))
    codes = [np.ravel_multi_index(table.T, dims) for table in raw]
    anchors = dict(enumerate(range(len(history))))
    first, _ = native.updates.unread.compile_tables(visible, {**plan, 'anchors': anchors}, public.turn)
    before = [np.asarray(first[i][runtime['unread_mode']]) for i in anchors]
    protected = plan['carrier'] | plan['preference']
    chosen, closed = BASE.policy.compose(visible, public.turn, history, grid, codes, before,
                                         protected, incumbent, selection, facts)
    if any(edits.values()):
        tables, _, _ = policy.tables(grid, dims, history, before, closed, protected, facts, edits)
        merged = tables[MODE]
    else:
        merged = closed
    return incumbent, chosen, grid, closed, merged


def replay(dialogues, addresses, models, configuration, recap_mode):
    runtime = configuration[0]
    original = {tuple(r['key']): r['arms'] for r in native.replay(dialogues, addresses, models, runtime)}
    pending = {key: {'history': history} for key, history in addresses.items()}
    for frame, _, _, prefix, _, _, dialogue, _ in native.SCREEN.model_records(
            dialogues, pending, models.reader, models.calibration):
        key = frame.key
        history, previous = addresses[key], original.pop(key)
        incumbent, chosen, grid, closed, merged = frame_tables(dialogue, prefix, history, models, configuration, recap_mode)
        if previous['candidate']['reads'] != [history[incumbent]]:
            raise ValueError('The composed SGD candidate changed its predecessor read')
        selected = {alias: history.index(previous[m]['reads'][0]) for m, alias in SHARED.items()}
        updated = {name: native.pack(history[q], grid[merged[q]])
                   for name, q in {'candidate': chosen, FIXED: incumbent, **selected}.items()}
        arms = {**previous, OFFER: previous['candidate'],
                PREVIOUS: native.pack(history[chosen], grid[closed[chosen]]), **updated}
        yield {'key': key, 'arms': arms}
    if pending or original:
        raise ValueError('The composed SGD replay did not cover the complete locked roster')


def predict_release(args, frozen):
    receipt, configuration, recap_mode = frozen_recipe()
    if frozen['sgd_prediction']['confirmed_repairs'] != receipt:
        raise ValueError('The composed SGD replay recipe changed after locking')
    specs, models = read(args.input), native.load_models(args.sgd)
    predictions = {}
    for group, domain in GROUPS.items():
        if domain != 'sgd':
            continue
        roster = frozen['intake']['groups'][group]['roster']
        addresses = {(r['native_id'], f['service'], f['turn']): f['addresses']
                     for r in roster for f in r['frames']}
        wanted = {key[:2] for key in addresses}
        path = args.input.parent/specs[group]['input']
        dialogues = [d for d in native.SCREEN.read_split(path, multi=True)[0] if (d.cluster, d.service) in wanted]
        predictions[group] = list(replay(dialogues, addresses, models, configuration, recap_mode))
    return predictions
