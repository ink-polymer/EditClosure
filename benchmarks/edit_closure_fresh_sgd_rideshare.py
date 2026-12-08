"""Freeze the training-selected rider-count guard on the native lifecycle replay."""

from dataclasses import replace
from pathlib import Path

from experiments.io import sha
from . import edit_closure_fresh_sgd_lifecycle as lifecycle
from . import edit_closure_sgd_rideshare_count as policy
from .edit_closure_holdout_intake import GROUPS, read


MODE = 'service_lifecycle_rider_count'
SELECTED = 'preserve_count'
NATIVE, CONFIRMED = lifecycle.native, lifecycle.confirmed
ROOT = Path(__file__).with_name('results')/'edit_closure_blind_intake_20261126'
TRAIN = ROOT/'sgd-rideshare-count-20261202/training.json'
REPLAY = ROOT/'sgd_rideshare_count_replay.py'
OLD_TRAIN = ROOT/'sgd-confirmed-repairs-20261202/training.jsonl.gz'


def frozen_recipe():
    parent, configuration, recap = lifecycle.frozen_recipe()
    train = read(TRAIN)
    effect = train['effects'][SELECTED]
    if (train['stage'] != 'original_training_rideshare_count_screen' or train['source'] != sha(REPLAY)
            or train['policy'] != sha(policy.__file__) or train['archive'] != sha(OLD_TRAIN)
            or train['recipe'] != parent or train['read_budget'] != 1 or train['selected'] != SELECTED
            or any(effect['regressions'].values()) or effect['all_address_clean_regressions']
            or not effect['gain_pp']['iid25'] > 0):
        raise ValueError('The rider-count switch lacks the locked original training evidence')
    recipe = {'implementation': sha(__file__), 'policy': sha(policy.__file__), 'training': sha(TRAIN),
              'mode': SELECTED, 'parent': parent, 'read_budget': 1}
    return recipe, configuration, recap


def switches(dialogues, addresses, models, configuration, recap):
    from .results.edit_closure_blind_intake_20261126.sgd_confirmed_repairs_replay import JOINT

    rides = [d for d in dialogues if d.service == policy.SERVICE]
    pending = {key: {'history': menu} for key, menu in addresses.items() if key[1] == policy.SERVICE}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(
            rides, pending, models.reader, models.calibration):
        visible = NATIVE.witness.shared.previous.masked(dialogue, prefix.turn)
        evidence = policy.proposal(visible, prefix.turn)
        if evidence is None:
            continue
        menu = addresses[frame.key]
        _, prior, grid, _, tables = CONFIRMED.frame_tables(dialogue, prefix, menu, models, configuration, recap)
        if visible.slots[menu[prior][0]] != policy.COUNT_SLOT:
            continue
        public = replace(prefix, fields=(), reference=())
        plan, *_ = NATIVE.updates.COMPOSITION.public(visible, public, models.request, None)
        facts = JOINT.candidate_facts(dialogue, visible, prefix.turn, menu, configuration, recap)
        protected = {**{e.slot: e.value for e in facts.edits}, **plan['carrier'], **plan['preference']}
        chosen, outputs = policy.compile_read(visible.slots, grid, tuple(map(len, visible.domains)), menu, (),
                                              tables, protected, prior, evidence, SELECTED)
        if outputs is not tables:
            raise ValueError('The count guard changed the frozen decoder')
        if chosen != prior:
            yield frame.key, (NATIVE.pack(menu[prior], grid[tables[prior]]),
                              NATIVE.pack(menu[chosen], grid[tables[chosen]]))
    if pending:
        raise ValueError('The count guard skipped a locked ride-sharing frame')


def replay(dialogues, addresses, models, configuration, recap):
    revised = dict(switches(dialogues, addresses, models, configuration, recap))
    for row in lifecycle.replay(dialogues, addresses, models, configuration, recap):
        key = tuple(row['key'])
        if key not in revised:
            yield row
            continue
        prior, new = revised.pop(key)
        if row['arms']['candidate'] != prior:
            raise ValueError(f'The count guard changed the starting response table at {key}')
        yield {**row, 'arms': {**row['arms'], 'candidate': new}}
    if revised:
        raise ValueError('The selected read was left outside the original prediction roster')


def predict_release(args, frozen):
    receipt, configuration, recap = frozen_recipe()
    if frozen['sgd_prediction']['rideshare_count'] != receipt:
        raise ValueError('The rider-count replay changed after locking')
    specs, models = read(args.input), NATIVE.load_models(args.sgd)
    predictions = {}
    for group, domain in GROUPS.items():
        if domain != 'sgd':
            continue
        roster = frozen['intake']['groups'][group]['roster']
        addresses = {(r['native_id'], f['service'], f['turn']): f['addresses']
                     for r in roster for f in r['frames']}
        wanted = {key[:2] for key in addresses}
        path = args.input.parent/specs[group]['input']
        dialogues = [d for d in NATIVE.SCREEN.read_split(path, multi=True)[0] if (d.cluster, d.service) in wanted]
        predictions[group] = list(replay(dialogues, addresses, models, configuration, recap))
    return predictions
