"""Compile the trained banking, hospitality and airline updates on native SGD prefixes."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.io import sha
from . import edit_closure_fresh_sgd_confirmed as confirmed
from . import edit_closure_sgd_airline_lifecycle as airline
from . import edit_closure_sgd_bank_account_roles as closure
from . import edit_closure_sgd_bank_lifecycle as bank
from . import edit_closure_sgd_channel_dominance as dominance
from . import edit_closure_sgd_hospitality_scope as hospitality
from .edit_closure_holdout_intake import GROUPS, read


MODE = 'service_lifecycle'
REFERENCE = 'frozen_confirmed_public_repairs'
CONTROLS = (REFERENCE,)
ADDRESS_REFERENCE = {confirmed.PREVIOUS: REFERENCE}
EDIT_AND_ROUTE = 'explicit_update_and_route'
AIRLINE = 'linked_replace'
native = confirmed.native


def _screen(summary, folds, mode):
    return (summary['clean_repairs'] > 0 and summary['clean_regressions'] == 0
            and summary['all_address_clean_regressions'] == 0 and summary['gain_pp']['iid25'] > 1e-12
            and all(delta >= -1e-12 for delta in summary['gain_pp'].values())
            and all(not fold or fold[mode]['gain_pp']['iid25'] >= -1e-12 for fold in folds))


def frozen_recipe():
    from .results.edit_closure_blind_intake_20261126 import sgd_airline_lifecycle_replay as air_run
    from .results.edit_closure_blind_intake_20261126 import sgd_bank_lifecycle_replay as bank_run
    from .results.edit_closure_blind_intake_20261126 import sgd_hospitality_scope_replay as lodging_run

    previous, configuration, recap_mode = confirmed.frozen_recipe()
    root = Path(bank_run.__file__).parent
    components = {}
    for name, folder, driver, policy, section, required in (
            ('bank', 'sgd-bank-lifecycle-20261202', bank_run, bank, ('effects',), EDIT_AND_ROUTE),
            ('hospitality', 'sgd-hospitality-scope-20261202', lodging_run, hospitality,
             ('groups', 'all', 'effects'), EDIT_AND_ROUTE),
            ('flight', 'sgd-airline-lifecycle-20261202', air_run, airline, ('stats',), AIRLINE)):
        lock_path = root/folder/'freeze.json'
        trace = lock_path.with_name('training.jsonl.gz')
        lock = read(lock_path)
        summaries = lock
        for field in section:
            summaries = summaries[field]
        if (lock['parent'] != previous['training_freeze'] or lock['trace'] != sha(trace)
                or lock['read_budget'] != 1 or lock['source'] != sha(driver.__file__)
                or lock['policy'] != sha(policy.__file__) or required not in lock['admitted']
                or (name != 'flight' and lock['selected'] != required)
                or not _screen(summaries[required], lock.get('folds', ()), required)):
            raise ValueError(f'The {name} component does not match its passing one-read training freeze')
        components[name] = {'mode': required, 'training_choice': lock['selected'], 'freeze': sha(lock_path),
                            'training_trace': lock['trace'], 'driver': lock['source'], 'policy': lock['policy']}
    dependencies = (bank.balance, bank.transfer, bank.transfer.booking, bank.transfer.recipient,
                    closure, dominance, hospitality.dining, hospitality.rooms, hospitality.room_route,
                    hospitality.quantities, airline.choice, airline.choice.handoff, airline.intent)
    recipe = {'implementation': sha(__file__), 'parent': previous, 'mode': MODE, 'components': components,
              'read_budget': 1, 'controls': list(CONTROLS),
              'prefix_compilers': {m.__name__: sha(m.__file__) for m in dependencies}}
    return recipe, configuration, recap_mode


def _choose_bank(panels, grid, history, chosen, terminal, receipts, margin):
    return bank.transfer.booking.decide(panels, grid, history, chosen, margin, terminal, receipts)


def evidence(dialogue, turn, history, chosen, receipt_mode):
    family = dialogue.service.split('_', 1)[0]
    if family == 'Banks':
        edits, receipts, _ = bank.evidence(dialogue, turn, history, receipt_mode)
        return edits, receipts, {}, _choose_bank
    if family in ('Hotels', 'Restaurants'):
        edits, receipts, extra = hospitality.evidence(dialogue, turn, history, chosen)
        return edits, receipts, extra, dominance.choose
    if family == 'Flights':
        return airline.proposals(dialogue, turn, history)[AIRLINE], {}, {}, None
    return (), {}, {}, None


def updated_tables(dialogue, prefix, history, models, configuration, recap_mode, grid, chosen, merged):
    from .results.edit_closure_blind_intake_20261126.sgd_confirmed_repairs_replay import JOINT

    runtime = configuration[0]
    settings = runtime['booking_receipt_route']
    visible = native.witness.shared.previous.masked(dialogue, prefix.turn)
    args = prefix.turn, history, chosen, settings['selected']
    signal = evidence(visible, *args)
    if signal != evidence(dialogue, *args):
        raise ValueError('A service update depended on a hidden value or a future turn')
    edits, receipts, extra, decide = signal
    if not edits:
        return chosen, merged
    public = replace(prefix, fields=(), reference=())
    plan, _, *_ = native.updates.COMPOSITION.public(visible, public, models.request, None)
    if plan['history'] != history:
        raise ValueError('A service update changed the frozen legal address menu')
    indices = dict(enumerate(range(len(history))))
    anchors, _ = native.updates.unread.compile_tables(visible, {**plan, 'anchors': indices}, public.turn)
    before = [np.asarray(anchors[q][runtime['unread_mode']]) for q in indices]
    facts = JOINT.candidate_facts(dialogue, visible, public.turn, history, configuration, recap_mode)
    established = {**{e.slot: e.value for e in facts.edits}, **plan['carrier'], **plan['preference']}
    allowed = tuple(e for e in edits if established.get(e.slot, e.value) == e.value)
    if not allowed:
        return chosen, merged
    dims = tuple(map(len, visible.domains))
    panels = closure.compile_tables(grid, dims, history, before, merged, established, allowed)
    if decide is not None:
        terminal = extra | {e.slot: e.value for e in allowed}
        chosen = decide(panels, grid, history, chosen, terminal, receipts, settings['margin'])
    return chosen, panels


def replay(dialogues, addresses, models, configuration, recap_mode):
    runtime = configuration[0]
    original = {tuple(r['key']): r['arms'] for r in native.replay(dialogues, addresses, models, runtime)}
    pending = {key: {'history': history} for key, history in addresses.items()}
    for frame, _, _, prefix, _, _, dialogue, _ in native.SCREEN.model_records(
            dialogues, pending, models.reader, models.calibration):
        key = frame.key
        history, previous = addresses[key], original.pop(key)
        incumbent, chosen, grid, closed, merged = confirmed.frame_tables(dialogue, prefix, history, models,
                                                                          configuration, recap_mode)
        if previous['candidate']['reads'] != [history[incumbent]]:
            raise ValueError('The lifecycle candidate changed the frozen comparison address')
        new_read, panels = updated_tables(dialogue, prefix, history, models, configuration, recap_mode, grid, chosen, merged)
        selected = {alias: history.index(previous[m]['reads'][0]) for m, alias in confirmed.SHARED.items()}
        edited = {name: native.pack(history[q], grid[panels[q]])
                  for name, q in {'candidate': new_read, confirmed.FIXED: incumbent, **selected}.items()}
        controls = {confirmed.OFFER: previous['candidate'], confirmed.PREVIOUS: native.pack(history[chosen], grid[closed[chosen]]),
                    REFERENCE: native.pack(history[chosen], grid[merged[chosen]])}
        yield {'key': key, 'arms': {**previous, **controls, **edited}}
    if pending or original:
        raise ValueError('The lifecycle candidate did not cover the complete locked roster')


def predict_release(args, frozen):
    receipt, configuration, recap_mode = frozen_recipe()
    if frozen['sgd_prediction']['lifecycle'] != receipt:
        raise ValueError('The lifecycle replay recipe changed after locking')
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
