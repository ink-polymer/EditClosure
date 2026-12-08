"""Replay the frozen SGD candidate and its original one-read controls on native dialogue prefixes."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

from experiments.io import sha
from . import benchmark_edit_closure_robust_sgd as robust
from . import benchmark_edit_closure_sgd_grounded_acquisition as compound
from . import benchmark_edit_closure_sgd_numeric_screen as numeric
from . import benchmark_edit_closure_sgd_request_calibration_replay as request
from . import benchmark_edit_closure_sgd_witness_replay as witness
from . import edit_closure_fresh_sgd_updates as updates
from .edit_closure_holdout_intake import GROUPS, read


BASE = Path(__file__).resolve().parent/'results'
SCREEN = witness.screen
LEGACY = SCREEN.legacy
STAGE = 'fresh_sgd_frozen_predictions'
MODES = ('original', 'quantity_revision', 'scoped_quantity', *updates.WITNESS_MODES)
INPUTS = {name: BASE/f'edit_closure_{path}' for name, path in {
    'energy': 'sgd_state_energy_20261125/complete-development.json',
    'joint': 'sgd_joint_posterior_20261125/development.json',
    'unary': 'sgd_slot_posterior_20261125/development.json',
    'reader': 'sgd_temporal_screen_20261124/model.joblib',
    'reader_freeze': 'sgd_temporal_screen_20261124/freeze.json',
    'calibration': 'sgd_slot_calibration_20261125/development.json',
    'decoder': 'sgd_read_responsibility_20261125/boundary-development.json',
    'calibrated': 'sgd_request_calibration_20261125/development.json',
    'request_freeze': 'sgd_request_calibration_20261125/history/freeze.json',
    'screen_freeze': 'sgd_refit_screen_20261125/freeze.json',
    'screen_model': 'sgd_refit_screen_20261125/fit.joblib',
    'reward_freeze': 'sgd_expected_reward_20261124/freeze.json',
    'reward_model': 'sgd_expected_reward_20261124/model.joblib',
    'robust_model': 'robust_20261124/sgd-frozen.joblib',
    'cohorts': 'robust_20261124/sgd-confirmation.json',
    'numeric_development': 'sgd_numeric_grounding_20261125/development.json',
    'backbone': 'sgd_terminal_evidence_20261125/development.json',
    'compound_freeze': 'sgd_grounded_acquisition_20261125/freeze.json',
}.items()}


def identities(mode='original'):
    if mode not in MODES:
        raise ValueError(f'Unknown frozen SGD candidate: {mode}')
    inputs = {k: sha(p) for k, p in INPUTS.items()}
    lock, old, reward, compound_lock = (read(INPUTS[k]) for k in ('request_freeze', 'screen_freeze',
                                                                 'reward_freeze', 'compound_freeze'))
    for record in (lock, old, compound_lock):
        for k, digest in record['inputs'].items():
            if k in inputs and inputs[k] != digest:
                raise ValueError(f'Original SGD replay input changed: {k}')
    for k, receipt in [('screen_model', old), ('reward_model', reward), ('robust_model', read(INPUTS['cohorts']))]:
        if inputs[k] != receipt['model']:
            raise ValueError(f'Original SGD selector changed: {k}')
    if (lock['source'] != sha(request.__file__) or lock['method'] != request.METHOD or lock['rate'] != SCREEN.RATE
            or tuple(lock['controls']) != request.CONTROLS or old['sources'] != SCREEN.sources()
            or reward['sources'] != SCREEN.earlier.sources()):
        raise ValueError('The fixed SGD candidate or its original selector code changed')
    result = {'implementation': sha(__file__), 'inputs': inputs,
            'sources': {Path(m.__file__).name: sha(m.__file__) for m in
                        (witness, request, request.experiment, request.experiment.calibration, witness.candidate,
                         witness.energy, witness.joint, robust, numeric, compound, compound.compounds,
                         compound.trial, compound.rank)}}
    if mode != 'original':
        result['quantity_revision'] = updates.identities(inputs, scoped=mode == 'scoped_quantity',
                                                          request_witness=mode in updates.WITNESS_MODES,
                                                          cabin_inquiry=mode in updates.CABIN_MODES,
                                                          public_receipt_route=mode in updates.PUBLIC_MODES,
                                                          transaction_receipt_route=mode in updates.TRANSACTION_MODES,
                                                          unread_request_route=mode in updates.UNREAD_MODES,
                                                          booking_receipt_route=mode in updates.BOOKING_MODES,
                                                          carrier_intent=mode in updates.CARRIER_MODES,
                                                          quantity_receipt_route=mode in updates.QUANTITY_RECEIPT_MODES,
                                                          ungrounded_attributes=mode in updates.UNGROUNDED_ATTRIBUTE_MODES,
                                                          carrier_composition=mode in updates.CARRIER_COMPOSITION_MODES,
                                                          booking_quantities=mode == updates.BOOKING_QUANTITY_MODE,
                                                          restaurant_property_mode=mode in updates.RESTAURANT_PROPERTY_MODES,
                                                          offer_binding_mode=mode == updates.OFFER_BINDING_MODE)
    return result


@dataclass(frozen=True)
class Models:
    reader: dict
    calibration: dict
    request: tuple
    legacy_robust: dict
    legacy_control: object
    reward: object
    reward_rule: tuple
    selector: object
    compound: tuple


def load_models(data):
    identities()
    reader, legacy, reward, selector = (joblib.load(INPUTS[k]) for k in ('reader', 'robust_model',
                                                                         'reward_model', 'screen_model'))
    energy, joint, unary, decoder, calibrated, calibration = (read(INPUTS[k]) for k in
        ('energy', 'joint', 'unary', 'decoder', 'calibrated', 'calibration'))
    frozen = (np.asarray(unary['fit']['weights']), [tuple(x) for x in joint['named_pairs']],
              {k: np.asarray(x['weights']) for k, x in joint['fit']['uncertain'].items()})
    learned = (calibrated['terms'], {k: np.asarray(calibrated['fit'][k]) for k in ('pooled', 'context', 'schema')},
               list(map(np.asarray, calibrated['ensemble'])))
    request_models = frozen, np.asarray(energy['fit'][1]['weights']), tuple(map(np.asarray, decoder['weights'])), learned
    reader_lock = read(INPUTS['reader_freeze'])
    dev, _, stamp = SCREEN.read_split(data/'dev')
    if stamp != reader_lock['datasets'][1]:
        raise ValueError('The frozen SGD dev release changed')
    # This selector is refit only on the original dev data, exactly as in the first robust replay.
    public_fit = robust.noisy.collect(dev, reader['hasher'], reader['reader'])
    floor, floor_proof = robust.noisy.fit_floor(public_fit)
    if floor != reader['floor'] or floor_proof != read(INPUTS['cohorts'])['floor']:
        raise ValueError('The original SGD decoder floor changed')
    _, old_control, _ = robust.noisy.fit([robust.noisy.condition(p, floor) for p in public_fit], SCREEN.RATE)
    fitted = read(INPUTS['numeric_development'])
    other = numeric.train(SimpleNamespace(data=data), reader, calibration, reader_lock, fitted, read(INPUTS['backbone']))
    return Models(reader, calibration, request_models, legacy, old_control, reward,
                  tuple(read(INPUTS['reward_freeze'])['candidate_rule']), selector,
                  (*other, set(fitted['reader_training_services'])))


def legacy_address(prefix, models):
    """Compute the old robust selector from public posterior and address features."""
    score, _, ranks, _ = robust.noisy.design(prefix, SCREEN.RATE)
    basic = np.asarray([robust.control_inputs(x) for x in score])
    extra = []
    for (_, (_, prior, keep, writes)), rank in zip(prefix.anchors, ranks, strict=True):
        joint, masses, _, _ = robust.noisy.joint_readout(prior, keep, writes, SCREEN.RATE)
        mi = robust.information(joint, masses)
        mass = joint.sum(axis=0)
        order = np.sort(mass)
        extra.append((*rank, mi, robust.uncertainty(masses), float(order[-1]-order[-2]), float(order[-1]),
                      float(np.count_nonzero(writes)), float((joint.argmax(axis=1) != mass.argmax()).dot(masses))))
    options = range(len(ranks))
    addresses = {'analytic': max(options, key=lambda i: ranks[i][3]), 'mi': max(options, key=lambda i: extra[i][4]),
                 'ec2': max(options, key=lambda i: ranks[i][2]),
                 'learned_control': int(np.clip(models.legacy_control.predict(basic), -1., 1.).argmax())}
    vec = robust.Frame((prefix.cluster, prefix.service, prefix.turn), np.column_stack((score, extra)), basic,
                       addresses, np.zeros(len(ranks)), ())
    row = robust.state(vec, models.legacy_robust['matched'])
    forecast, = robust.forecasts([row], models.legacy_robust['models'])
    return robust.selected(row, forecast, models.legacy_robust['winner']['setting'])


def pack(address, states):
    buckets = {}
    for received, state in enumerate(states, 2):
        buckets.setdefault(tuple(map(int, state)), []).append(received)
    return {'reads': [list(address)], 'branches': [{'responses': y, 'state': list(x)} for x, y in buckets.items()]}


def legacy_states(prefix, q):
    slot, (_, prior, keep, writes) = prefix.anchors[q]
    _, _, decoder, _ = robust.noisy.joint_readout(prior, keep, writes, SCREEN.RATE)
    other = [int(p.argmax()) for p in prefix.posterior]
    return [(*other[:slot], int(v), *other[slot+1:]) for v in decoder[2:]]


def replay(dialogues, roster, models, quantity_modes=None):
    """Use the locked frame and address roster, without reading historical outcomes."""
    pending = {key: {'history': history} for key, history in roster.items()}
    public = list(SCREEN.model_records(dialogues, pending, models.reader, models.calibration))
    if pending or len(public) != len(roster):
        raise ValueError('The SGD raw prefix replay did not cover the locked roster')
    older = [{'selected': {'replan': legacy_address(r[5], models)}} for r in public]
    baseline = list(LEGACY.predictions([r[2] for r in public], older, models.reader))
    legacy_choices = SCREEN.choose_group(public, baseline, models.selector, models.reward, models.reward_rule)
    for row, choices in zip(public, legacy_choices, strict=True):
        frame, _, _, prefix, previous, original, d, _ = row
        visible = witness.shared.previous.masked(d, prefix.turn)
        frozen, shape, decoder, _ = models.request
        history, reads, states = witness.policies(visible, prefix, frozen, shape, decoder, choices['editclosure'],
                                                 calibration=True)
        if history != roster[frame.key] or reads[witness.ARM] != reads['matched_ec2']:
            raise ValueError(f'The SGD candidate changed its legal matched read at {frame.key}')
        q = reads[witness.ARM]
        predictions, _ = request.predict(visible, prefix, q, *models.request)
        np.testing.assert_array_equal(predictions[:, 0], states[witness.ARM])
        arms = {name: pack(history[reads[name]], value) for name, value in states.items()}
        arms.update(candidate=pack(history[q], predictions[:, 1]), request_numeric=pack(history[q], predictions[:, 2]))
        arms.update({name: pack(history[at], legacy_states(original if name == 'archived_robust' else
                                                          previous if name.startswith('global_') else prefix, at))
                     for name, at in choices.items()})
        fitted, local, pooled, known = models.compound
        old_q = choices['editclosure']
        old_states = [output[2] for event, output, _ in compound.predictions(visible, prefix, fitted, local, pooled,
                                                                           d.service in known) if event.field == old_q]
        arms['archived_compound'] = pack(history[old_q], old_states)
        if set(arms) != {'candidate', *request.CONTROLS}:
            raise ValueError('The original one-read comparator roster changed')
        if quantity_modes is not None:
            arms[updates.ORIGINAL] = arms['candidate']
            arms.update({name: pack(address, table) for name, (address, table) in
                         updates.response_states(visible, prefix, models.request, quantity_modes, reads).items()})
        yield {'key': frame.key, 'arms': arms}


def predict_release(args, frozen):
    specs = read(args.input)
    models = load_models(args.sgd)
    quantity_modes = frozen['sgd_prediction'].get('quantity_revision')
    by_group = {}
    for group, domain in GROUPS.items():
        if domain != 'sgd':
            continue
        roster = frozen['intake']['groups'][group]['roster']
        addresses = {(r['native_id'], f['service'], f['turn']): f['addresses']
                     for r in roster for f in r['frames']}
        wanted = {key[:2] for key in addresses}
        path = args.input.parent/specs[group]['input']
        dialogues = [d for d in SCREEN.read_split(path, multi=True)[0] if (d.cluster, d.service) in wanted]
        by_group[group] = list(replay(dialogues, addresses, models, quantity_modes))
    return by_group
