"""Compile the training-selected SGD quantity revisions on public native prefixes."""

from pathlib import Path

import numpy as np

from benchmarks.replays import replay_source
from experiments.io import sha
from . import edit_closure_bootstrap_tail as bootstrap_tail
from . import edit_closure_fresh_sgd_request_witness as witness_update
from . import edit_closure_sgd_booking_quantities as booking_quantities_policy
from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_cabin_inquiry as cabin
from . import edit_closure_sgd_carrier_composition as composition
from . import edit_closure_sgd_carrier_intent as carrier
from . import edit_closure_sgd_offer_binding as offer_binding
from . import edit_closure_sgd_public_receipt_route as public_route
from . import edit_closure_sgd_quantity_receipts as quantity_receipts
from . import edit_closure_sgd_quantity_scope as scope
from . import edit_closure_sgd_restaurant_property as restaurant_property
from . import edit_closure_sgd_transaction_receipts as transaction_route
from . import edit_closure_sgd_ungrounded_attributes as attributes
from . import edit_closure_sgd_unread_requests as unread_requests
from .edit_closure_holdout_intake import read
from .replays.edit_closure_sgd_count_revisions_20261127 import replay as revision
from .replays.edit_closure_sgd_quantity_scope_20261127 import replay as scope_replay
from .replays.edit_closure_sgd_unread_commitment_20261127 import replay as unread


COMPOSITION = revision.ORIG
PERSISTENT = revision.before
ORIGINAL = 'original_iid25'
PRIOR_FILL = 'persistent_fill'
PEERS = COMPOSITION.PEERS
CONTROLS = (ORIGINAL, PRIOR_FILL, *PEERS)
FIXED_SCOPE = 'same_decoder_fixed_route'
PRIOR_QUANTITY = 'previous_quantity_revision'
SCOPED_CONTROLS = (*CONTROLS, FIXED_SCOPE, PRIOR_QUANTITY)
WITNESS_CONTROLS = (*SCOPED_CONTROLS, *witness_update.CONTROLS)
CABIN_MODE = 'cabin_inquiry'
PUBLIC_ROUTE_MODE = 'public_receipt_route'
TRANSACTION_ROUTE_MODE = 'transaction_receipt_route'
UNREAD_REQUEST_MODE = 'unread_request_route'
BOOKING_RECEIPT_MODE = 'booking_receipt_route'
CARRIER_INTENT_MODE = 'carrier_intent'
QUANTITY_RECEIPT_MODE = 'quantity_receipt_route'
UNGROUNDED_ATTRIBUTE_MODE = 'ungrounded_attributes'
CARRIER_COMPOSITION_MODE = 'carrier_composition'
BOOKING_QUANTITY_MODE = 'booking_quantities'
OFFER_BINDING_MODE = 'offer_binding'
OFFER_BINDING_REFERENCE = 'previous_closed_decoder'
RESTAURANT_PROPERTY_MODES = (restaurant_property.MODE, OFFER_BINDING_MODE)
CARRIER_COMPOSITION_MODES = (CARRIER_COMPOSITION_MODE, BOOKING_QUANTITY_MODE, *RESTAURANT_PROPERTY_MODES)
UNGROUNDED_ATTRIBUTE_MODES = (UNGROUNDED_ATTRIBUTE_MODE, *CARRIER_COMPOSITION_MODES)
QUANTITY_RECEIPT_MODES = (QUANTITY_RECEIPT_MODE, *UNGROUNDED_ATTRIBUTE_MODES)
CARRIER_MODES = (CARRIER_INTENT_MODE, *QUANTITY_RECEIPT_MODES)
BOOKING_MODES = (BOOKING_RECEIPT_MODE, *CARRIER_MODES)
UNREAD_MODES = (UNREAD_REQUEST_MODE, *BOOKING_MODES)
TRANSACTION_MODES = (TRANSACTION_ROUTE_MODE, *UNREAD_MODES)
PUBLIC_MODES = (PUBLIC_ROUTE_MODE, *TRANSACTION_MODES)
CABIN_MODES = (CABIN_MODE, *PUBLIC_MODES)
WITNESS_MODES = (witness_update.MODE, *CABIN_MODES)
PEER_READS = ('matched_ec2', 'matched_independent', 'matched_mi')
FREEZES = {
    label: Path(module.__file__).with_name(directory)/'freeze.json'
    for label, module, directory in (('composition', COMPOSITION, 'run'), ('unread', unread, 'final'),
                                      ('persistent', PERSISTENT, 'final'), ('revision', revision, 'run'))
}


def identities(inputs, *, scoped=False, request_witness=False, cabin_inquiry=False, public_receipt_route=False,
               transaction_receipt_route=False, unread_request_route=False, booking_receipt_route=False,
               carrier_intent=False, quantity_receipt_route=False, ungrounded_attributes=False, carrier_composition=False,
               booking_quantities=False, restaurant_property_mode=False, offer_binding_mode=False):
    restaurant_property_mode = restaurant_property_mode or offer_binding_mode
    booking_quantities = booking_quantities or restaurant_property_mode
    carrier_composition = carrier_composition or booking_quantities
    ungrounded_attributes = ungrounded_attributes or carrier_composition
    quantity_receipt_route = quantity_receipt_route or ungrounded_attributes
    carrier_intent = carrier_intent or quantity_receipt_route
    booking_receipt_route = booking_receipt_route or carrier_intent
    unread_request_route = unread_request_route or booking_receipt_route
    transaction_receipt_route = transaction_receipt_route or unread_request_route
    public_receipt_route = public_receipt_route or transaction_receipt_route
    cabin_inquiry = cabin_inquiry or public_receipt_route
    request_witness = request_witness or cabin_inquiry
    receipts = {name: sha(path) for name, path in FREEZES.items()}
    composed, early, prior, final = (read(FREEZES[name]) for name in FREEZES)
    if (composed['mode'] != COMPOSITION.BASE or early['mode'] not in unread.policy.MODES
            or prior['mode'] != revision.BASE or final['selected'] not in revision.ARMS
            or (composed['read_budget'], early['read_budget'], prior['one_read'], final['read_budget']) != (1, 1, 1, 1)
            or early['baseline'] != receipts['composition'] or final['previous'] != receipts['persistent']
            or composed['design_rate'] != .25
            or any(inputs[k] != value for k, value in composed['inputs'].items())):
        raise ValueError('The SGD quantity decisions do not match the frozen one-read backbones')
    modules = (COMPOSITION, unread, PERSISTENT, revision)
    if any(lock['source'] != sha(module.__file__) for lock, module in zip((composed, early, prior, final), modules, strict=True)):
        raise ValueError('A training-selected SGD stage changed its replay source')
    if any(lock['policy'] != sha(module.policy.__file__)
           for lock, module in zip((early, prior, final), modules[1:], strict=True)):
        raise ValueError('A training-selected SGD stage changed its update policy')
    allocation = COMPOSITION.ALLOCATION
    reachable = allocation.PRIOR
    confirmation = reachable.PRIOR.confirmed
    sources = (allocation, allocation.policy, allocation.prior.parent.evidence, allocation.prior.TRANSPORT,
               reachable, reachable.parent, reachable.parent.rule, reachable.AUDIT.evidence, reachable.AUDIT.rule,
               confirmation.rule, confirmation.prior.recap_guard, confirmation.prior.rule,
               COMPOSITION.selector, COMPOSITION.compose.CARRIER.policy, COMPOSITION.compose.replay.policy,
               revision.policy.earlier)
    result = {'implementation': sha(__file__), 'freezes': receipts, 'unread_mode': early['mode'],
              'revision_mode': final['selected'], 'sources': {m.__name__: sha(m.__file__) for m in sources}}
    if scoped or request_witness:
        path = Path(scope_replay.__file__).with_name('run')/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(scope_replay.__file__) or selected['rules'] != sha(scope.__file__)
                or selected['training_sha256'] != sha(path.with_name('training.jsonl.gz'))
                or selected['inputs']['tables_from'][0] != final['training'] or selected['read_budget'] != 1
                or selected['selected'] not in scope.MODES or selected['route'] not in scope.ROUTES
                or selected['route_margin'] != COMPOSITION.MARGIN):
            raise ValueError('The SGD scope or route does not match the training-selected recipe')
        result['quantity_scope'] = {'freeze': sha(path), 'bound': sha(scope.interval.__file__), 'mode': selected['selected'],
                                    'route': selected['route'], 'margin': selected['route_margin']}
    if request_witness:
        result['request_witness'] = witness_update.identities(result['quantity_scope'])
    if cabin_inquiry:
        campaign = witness_update.RESULTS/'edit_closure_blind_intake_20261126'
        path = campaign/'sgd-cabin-inquiry'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_cabin_inquiry_replay.py')) or selected['rule'] != sha(cabin.__file__)
                or selected['parent'] != result['request_witness']['freezes']['route'] or selected['read_budget'] != 1
                or selected['selected'] not in cabin.MODES or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD cabin-inquiry stage changed')
        result[CABIN_MODE] = {'freeze': sha(path), 'selected': selected['selected']}
    if public_receipt_route:
        path = campaign/'sgd-public-receipt-route'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_public_receipt_route_replay.py'))
                or selected['rule'] != sha(public_route.__file__) or selected['parent'] != result[CABIN_MODE]['freeze']
                or selected['read_budget'] != 1 or selected['margin'] != result['request_witness']['margin']
                or selected['selected'] not in public_route.MODES or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD public-receipt route stage changed')
        result[PUBLIC_ROUTE_MODE] = {'freeze': sha(path), 'selected': selected['selected'], 'margin': selected['margin']}
    if transaction_receipt_route:
        path = campaign/'sgd-transaction-receipt-route'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_transaction_receipt_replay.py'))
                or selected['rule'] != sha(transaction_route.__file__) or selected['parent'] != result[PUBLIC_ROUTE_MODE]['freeze']
                or selected['read_budget'] != 1 or selected['margin'] != result[PUBLIC_ROUTE_MODE]['margin']
                or selected['interval_guard'] != sha(bootstrap_tail.__file__)
                or selected['selected'] != transaction_route.MODE or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD transaction-receipt route stage changed')
        result[TRANSACTION_ROUTE_MODE] = {'freeze': sha(path), 'selected': selected['selected'], 'margin': selected['margin']}
    if unread_request_route:
        path = campaign/'sgd-unread-request-route'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_unread_request_replay.py'))
                or selected['rule'] != sha(unread_requests.__file__) or selected['parent'] != result[TRANSACTION_ROUTE_MODE]['freeze']
                or selected['itinerary'] != sha(unread_requests.itinerary.__file__) or selected['read_budget'] != 1
                or selected['interval_guard'] != sha(bootstrap_tail.__file__)
                or selected['selected'] != unread_requests.ROUTED or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD unread-request route stage changed')
        result[UNREAD_REQUEST_MODE] = {'freeze': sha(path), 'selected': selected['selected'],
                                      'margin': result[TRANSACTION_ROUTE_MODE]['margin']}
    if booking_receipt_route:
        path = campaign/'sgd-booking-receipt-route'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_booking_receipt_replay.py'))
                or selected['rule'] != sha(booking.__file__) or selected['parent'] != result[UNREAD_REQUEST_MODE]['freeze']
                or selected['read_budget'] != 1 or selected['margin'] != result[UNREAD_REQUEST_MODE]['margin']
                or selected['interval_guard'] != sha(bootstrap_tail.__file__)
                or selected['selected'] not in booking.MODES or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD booking-receipt route stage changed')
        result[BOOKING_RECEIPT_MODE] = {'freeze': sha(path), 'selected': selected['selected'], 'margin': selected['margin']}
    if carrier_intent:
        path = campaign/'sgd-carrier-intent'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_carrier_intent_replay.py'))
                or selected['policy'] != sha(carrier.__file__) or selected['itinerary'] != sha(carrier.itinerary.__file__)
                or selected['parent'] != result[BOOKING_RECEIPT_MODE]['freeze']
                or (selected['read_budget'], selected['design_rate']) != (1, .25)
                or selected['selected'] not in carrier.MODES or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD carrier intent stage changed')
        result[CARRIER_INTENT_MODE] = {'freeze': sha(path), 'selected': selected['selected']}
    if quantity_receipt_route:
        path = campaign/'sgd-quantity-receipt-route'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_quantity_receipt_replay.py'))
                or selected['policy'] != sha(quantity_receipts.__file__)
                or selected['revision'] != sha(quantity_receipts.revisions.__file__)
                or selected['parent'] != result[CARRIER_INTENT_MODE]['freeze'] or selected['read_budget'] != 1
                or selected['margin'] != result[BOOKING_RECEIPT_MODE]['margin']
                or selected['selected'] not in quantity_receipts.WINDOWS or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD quantity receipt route changed')
        result[QUANTITY_RECEIPT_MODE] = {'freeze': sha(path), 'selected': selected['selected'], 'margin': selected['margin']}
    if ungrounded_attributes:
        path = campaign/'sgd-ungrounded-attributes'/'freeze.json'
        selected = read(path)
        if (selected['source'] != sha(replay_source(campaign/'sgd_ungrounded_attribute_replay.py'))
                or selected['policy'] != sha(attributes.__file__) or selected['cabin'] != sha(attributes.cabin.__file__)
                or selected['boolean'] != sha(attributes.boolean.__file__)
                or selected['parent'] != result[QUANTITY_RECEIPT_MODE]['freeze'] or selected['read_budget'] != 1
                or selected['selected'] not in attributes.MODES or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD ungrounded-attribute stage changed')
        result[UNGROUNDED_ATTRIBUTE_MODE] = {'freeze': sha(path), 'selected': selected['selected']}
    if carrier_composition:
        path = campaign/'sgd-carrier-composition'/'freeze.json'
        selected = read(path)
        dependencies = {m.__name__: sha(m.__file__) for m in (composition.requests, composition.carrier, composition.unread)}
        if (selected['source'] != sha(replay_source(campaign/'sgd_carrier_composition_replay.py'))
                or selected['policy'] != sha(composition.__file__) or selected['dependencies'] != dependencies
                or selected['parent'] != result[UNGROUNDED_ATTRIBUTE_MODE]['freeze'] or selected['read_budget'] != 1
                or selected['selected'] != CARRIER_COMPOSITION_MODE or selected['admitted'] is not True):
            raise ValueError('The frozen SGD carrier composition changed')
        result[CARRIER_COMPOSITION_MODE] = {'freeze': sha(path)}
    if booking_quantities:
        path = campaign/'sgd-booking-quantities'/'freeze.json'
        selected = read(path)
        policy = booking_quantities_policy
        dependencies = {m.__name__: sha(m.__file__) for m in (policy.revisions, policy.quantity, policy.unread)}
        if (selected['source'] != sha(replay_source(campaign/'sgd_booking_quantity_replay.py'))
                or selected['policy'] != sha(policy.__file__) or selected['dependencies'] != dependencies
                or selected['parent'] != result[CARRIER_COMPOSITION_MODE]['freeze'] or selected['read_budget'] != 1
                or selected['selected'] not in policy.MODES or selected['selected'] not in selected['admitted']):
            raise ValueError('The frozen SGD booking quantity stage changed')
        result[BOOKING_QUANTITY_MODE] = {'freeze': sha(path), 'selected': selected['selected']}
    if restaurant_property_mode:
        result[restaurant_property.MODE] = restaurant_property.identities(
            campaign, result[BOOKING_QUANTITY_MODE]['freeze'], result[BOOKING_RECEIPT_MODE]['margin'])
    if offer_binding_mode:
        path = campaign/'sgd-offer-binding'/'training.json'
        screened = read(path)
        replay = campaign/'sgd_offer_binding_replay.py'
        flight = campaign/'sgd-cabin-commitment'/'flight-training.jsonl.gz'
        selected = screened['selected']
        if (screened['phase'] != 'flight_training_proposal_screen' or screened['source'] != sha(replay)
                or screened['policy'] != sha(offer_binding.__file__) or screened['parent'] != result[restaurant_property.MODE]
                or screened['read_budget'] != 1 or screened['baseline'] != sha(flight)
                or selected not in offer_binding.MODES or selected not in screened['admitted']
                or screened['overall'][selected]['gain_pp']['iid25'] <= 0
                or screened['overall'][selected]['all_address_clean_regressions']
                or any(fold[selected]['gain_pp']['iid25'] < -1e-12 for fold in screened['services'].values())):
            raise ValueError('The training-selected SGD offer binding changed')
        result[OFFER_BINDING_MODE] = {'freeze': sha(path), 'policy': sha(offer_binding.__file__), 'selected': selected}
    return result


def response_states(visible, prefix, frozen, modes, matched_reads):
    plan, grid, *_ = COMPOSITION.public(visible, prefix, frozen, None)
    history, selected = plan['history'], plan['incumbent']
    if history != [[slot, stamp] for slot, (stamp, *_) in prefix.anchors]:
        raise ValueError('The revised SGD decoder changed the one-read menu')
    if not np.array_equal(grid, unread.state_grid(tuple(map(len, visible.domains)))):
        raise ValueError('SGD quantity indices are inconsistent with the closed state grid')
    anchors = {'candidate': selected,
               **{name: matched_reads[method] for name, method in zip(PEERS, PEER_READS, strict=True)}}
    scoped = modes.get('quantity_scope')
    compile_anchors = dict(enumerate(range(len(history)))) if scoped else anchors
    tables, _ = unread.compile_tables(visible, {**plan, 'anchors': compile_anchors}, prefix.turn)
    policy = revision.policy
    direct, active, confirmed, mentions, _ = policy.trace(visible, prefix.turn)
    revisions = policy.updates(visible, prefix.turn, direct, active, confirmed, mentions)[modes['revision_mode']]
    prior = PERSISTENT.policy
    bindings, found = prior.trace(visible, prefix.turn)
    fill = prior.edits(visible, prefix.turn, bindings, found)[revision.BASE]
    protected = plan['carrier'] | plan['preference']
    before = {q: np.asarray(t[modes['unread_mode']]) for q, t in tables.items()}
    previous = {q: policy.earlier.apply(t, grid, history[q][0], protected, revisions) for q, t in before.items()}
    updated = previous
    booking_reference = None
    scoped_reference = None
    composed = CARRIER_COMPOSITION_MODE in modes
    if scoped:
        proposals = scope.supports(visible, prefix.turn)
        updated = {q: scope.responses(t, previous[q], grid, history[q][0], protected, proposals[scoped['mode']])
                   for q, t in before.items()}
        claims = {m: [(e.slot, e.value) for e in edits] for m, edits in proposals.items()}
        routes = scope.choose_routes([updated[q] for q in range(len(history))], tuple(map(len, visible.domains)),
                                     selected, claims, scoped['margin'])
        anchors.update(candidate=routes[scoped['route']])
        anchors[FIXED_SCOPE] = anchors[PRIOR_QUANTITY] = selected
        if request_witness := modes.get('request_witness'):
            reference = anchors['candidate']
            scoped_reference = updated[reference]
            chosen, updated = witness_update.responses(visible, prefix.turn, history, grid, before, updated,
                                                       protected, reference, request_witness)
            anchors['candidate'] = chosen
            anchors[witness_update.SCOPED_REFERENCE] = anchors[witness_update.ROUTE_REFERENCE] = reference
            if cabin_inquiry := modes.get(CABIN_MODE):
                proposals = cabin.proposals(visible, prefix.turn, history)[cabin_inquiry['selected']]
                updated = {q: scope.responses(before[q], updated[q], grid, slot, protected, proposals)
                           for q, (slot, _) in enumerate(history)}
            if receipt_route := modes.get(PUBLIC_ROUTE_MODE):
                claims, support = public_route.evidence(visible, prefix.turn, history)
                tables_by_address = [updated[q] for q in range(len(history))]
                choices = public_route.choose(tables_by_address, grid, history, chosen, claims, support, receipt_route['margin'])
                anchors['candidate'] = choices[receipt_route['selected']]
                if transaction := modes.get(TRANSACTION_ROUTE_MODE):
                    claims, support = transaction_route.evidence(visible, prefix.turn, history)
                    choices = public_route.choose(tables_by_address, grid, history, anchors['candidate'],
                                                  claims, support, transaction['margin'])
                    anchors['candidate'] = choices['uniform_and_rotation']
            if request_route := modes.get(UNREAD_REQUEST_MODE):
                edits = unread_requests.proposals(visible, prefix.turn)['combined']
                updated = {q: unread_requests.responses(before[q], updated[q], grid, slot, protected, edits)
                           for q, (slot, _) in enumerate(history)}
                anchors['candidate'], _ = unread_requests.certified_address(list(updated.values()), grid, history,
                                                                            anchors['candidate'], edits,
                                                                            request_route['margin'])
            if booking_route := modes.get(BOOKING_RECEIPT_MODE):
                claims, receipts = booking.evidence(visible, prefix.turn, history)[booking_route['selected']]
                anchors['candidate'] = booking.decide(list(updated.values()), grid, history, anchors['candidate'],
                                                       booking_route['margin'], claims, receipts)
            if carrier_intent := modes.get(CARRIER_INTENT_MODE):
                edits = carrier.proposals(visible, prefix.turn, history)[carrier_intent['selected']]
                updated = {q: unread_requests.responses(before[q], updated[q], grid, paid, protected, edits)
                           for q, (paid, _) in enumerate(history)}
            if quantity_route := modes.get(QUANTITY_RECEIPT_MODE):
                facts = quantity_receipts.evidence(visible, prefix.turn, history)[quantity_route['selected']]
                anchors['candidate'], _, _ = quantity_receipts.route(list(updated.values()), grid, history,
                                                                     anchors['candidate'], quantity_route['margin'],
                                                                     facts, (claims, receipts))
            if grounded := modes.get(UNGROUNDED_ATTRIBUTE_MODE):
                edits = attributes.proposals(visible, prefix.turn, history)[grounded['selected']]
                updated = {q: unread_requests.responses(before[q], updated[q], grid, paid, protected, edits)
                           for q, (paid, _) in enumerate(history)}
            if composed:
                edits = composition.proposals(visible, prefix.turn, history)
                updated = {q: composition.compose(before[q], updated[q], grid, paid, protected, edits)
                           for q, (paid, _) in enumerate(history)}
            if booking_quantities := modes.get(BOOKING_QUANTITY_MODE):
                edits = booking_quantities_policy.proposals(visible, prefix.turn, history)[booking_quantities['selected']]
                updated = {q: booking_quantities_policy.apply(before[q], updated[q], grid, paid, protected, edits)
                           for q, (paid, _) in enumerate(history)}
                if local := modes.get(restaurant_property.MODE):
                    incumbent = anchors['candidate']
                    booking_reference = updated[incumbent]
                    tables, q = restaurant_property.apply(visible, prefix.turn, prefix.posterior, grid, history,
                        list(before.values()), list(updated.values()), protected, incumbent, local['margin'])
                    updated = dict(enumerate(tables))
                    anchors[restaurant_property.BOOKING_REFERENCE] = incumbent
                    anchors[restaurant_property.FIXED_READ] = incumbent
                    anchors['candidate'] = q
    anchors[PRIOR_FILL] = selected
    offer_edits = ()
    if binding := modes.get(OFFER_BINDING_MODE):
        offer_edits = offer_binding.proposals(visible, prefix.turn, history)[binding['selected']]
        anchors[OFFER_BINDING_REFERENCE] = anchors['candidate']
    result = {}
    for name, q in anchors.items():
        paid, _ = history[q]
        max_unread = 1
        if name == PRIOR_QUANTITY:
            written = previous[q]
        elif name == witness_update.SCOPED_REFERENCE:
            written = scoped_reference
        elif name == PRIOR_FILL:
            written = policy.earlier.apply(before[q], grid, paid, protected, fill)
        elif name == restaurant_property.BOOKING_REFERENCE:
            written = booking_reference
            max_unread = 2
        else:
            written = updated[q]
            max_unread = 2 if composed else 1
            if offer_edits and (name == 'candidate' or name in PEERS):
                written = booking_quantities_policy.apply(before[q], written, grid, paid, protected, offer_edits)
        states = grid[written]
        changed = states != grid[before[q]]
        if len(written) != len(visible.domains[paid])-2 or changed[:, paid].any() or (changed.sum(axis=1) > max_unread).any():
            raise ValueError('An SGD quantity revision changed the paid slot or exceeded its unread edit limit')
        result[name] = (history[q], states)
    return result
