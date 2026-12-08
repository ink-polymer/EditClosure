"""Replay the frozen restaurant read choice with the independent ride-sharing guard."""

from dataclasses import replace

from experiments.io import sha
from . import edit_closure_fresh_sgd_rideshare as ride
from . import edit_closure_sgd_restaurant_read as policy
from .edit_closure_holdout_intake import GROUPS, read


MODE = 'service_lifecycle_rider_and_restaurant'
SELECTED = 'normalized_asserted_price'
NATIVE, CONFIRMED, LIFECYCLE = ride.NATIVE, ride.CONFIRMED, ride.lifecycle
ROOT = ride.ROOT
TRAIN = ROOT/'sgd-restaurant-normalized-read-20261202/training.json'
REPLAY = ROOT/'sgd_restaurant_read_replay.py'
TRAIN_TABLES = ROOT/'sgd-hospitality-scope-20261202/training.jsonl.gz'


def frozen_recipe():
    parent, configuration, recap = ride.frozen_recipe()
    train = read(TRAIN)
    effect = train['results'][SELECTED]
    if (train['stage'] != 'original_restaurant_read_screen' or train['source'] != sha(REPLAY)
            or train['policy'] != sha(policy.__file__) or train['source_table'] != sha(TRAIN_TABLES)
            or train['parent'] != parent['parent'] or train['read_budget'] != 1 or train['selected'] != SELECTED
            or any(effect['regressions'].values()) or not effect['gain_pp']['iid25'] > 0):
        raise ValueError('The restaurant switch lacks its original one-read training evidence')
    return {'implementation': sha(__file__), 'policy': sha(policy.__file__), 'pricing': sha(policy.price.__file__),
            'training': sha(TRAIN), 'mode': SELECTED, 'parent': parent, 'read_budget': 1}, configuration, recap


def switches(dialogues, addresses, models, configuration, recap):
    dining = [d for d in dialogues if d.service.startswith('Restaurants_')]
    pending = {key: {'history': menu} for key, menu in addresses.items() if key[1].startswith('Restaurants_')}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(
            dining, pending, models.reader, models.calibration):
        menu = addresses[frame.key]
        _, previous, grid, _, merged = CONFIRMED.frame_tables(dialogue, prefix, menu, models, configuration, recap)
        prior, tables = LIFECYCLE.updated_tables(dialogue, prefix, menu, models, configuration, recap,
                                                 grid, previous, merged)
        visible = NATIVE.witness.shared.previous.masked(dialogue, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        chosen = policy.choose(visible, public, menu, grid, tables, prior, SELECTED)
        if chosen != prior:
            yield frame.key, (NATIVE.pack(menu[prior], grid[tables[prior]]),
                              NATIVE.pack(menu[chosen], grid[tables[chosen]]))
    if pending:
        raise ValueError('The restaurant switch skipped a locked frame')


def replay(dialogues, addresses, models, configuration, recap):
    revised = dict(switches(dialogues, addresses, models, configuration, recap))
    for row in ride.replay(dialogues, addresses, models, configuration, recap):
        key = tuple(row['key'])
        if key not in revised:
            yield row
            continue
        old, new = revised.pop(key)
        if row['arms']['candidate'] != old:
            raise ValueError(f'The restaurant switch changed the starting response table at {key}')
        yield {**row, 'arms': {**row['arms'], 'candidate': new}}
    if revised:
        raise ValueError('The restaurant switch left the locked prediction roster')


def predict_release(args, frozen):
    recipe, configuration, recap = frozen_recipe()
    if frozen['sgd_prediction']['restaurant_read'] != recipe:
        raise ValueError('The restaurant switch changed after locking')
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
