"""Ground passenger and checked-baggage values in their active requests."""

import re

from . import edit_closure_sgd_booking_quantities as scope
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_quantity_receipts as quantity
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('accepted_manifest', 'manifest_reader', 'requested_passengers', 'explicit_checked_bags')
COUNT = r'(?:\d+|' + '|'.join(revisions.numeric.CARDINALS) + r')'
PURCHASE = re.compile(r'\b(?:book(?:ing)?|buy(?:ing)?|purchas(?:e|ing)|reserv(?:e|ing|ation))\b')
ITINERARY = re.compile(r'\b(?:flights?|tickets?|passengers?|seats?)\b')
MANIFEST = re.compile(r'\b(?:confirm(?:ing)?|verify|recap|is (?:that|this) (?:right|correct)|'
                      r'plans? to book|going to book)\b')
FOR_COUNT = re.compile(r'\b(?:flights?|tickets?) for (' + COUNT + r')\b'
                       r'(?=\s*(?:in\b|on\b|[,.!?]|$))')
OPTION = re.compile(r'\b(?:or|if|whether|unless|might|maybe|at (?:least|most)|up to|per person|per passenger)\b')
CHECKED = (
    re.compile(r'\bcheck(?:ing)?[ -]+(?:in )?(' + COUNT + r'|no) (?:checked )?bags?\b'),
    re.compile(r'\b(' + COUNT + r'|no) (?:checked (?:bags?|baggage)|bags? (?:to|that (?:i|we) (?:need to|will)) check(?: in)?)\b'),
)
ALLOWANCE = re.compile(r'\b(?:how many|allow(?:s|ed|ance|ances)?|includ(?:es|ed)|per ticket|'
                       r'can (?:i|we)|may (?:i|we)|(?:up to|at most|at least)|'
                       r'would it|is it|not|never|fewer|more than|extra)\b')


def absolute(text):
    return '0' if text == 'no' else revisions.numeric.CARDINALS.get(text, text)


def manifest_count(system, domain, names):
    if not ITINERARY.search(system) or not MANIFEST.search(system) or OPTION.search(system):
        return None
    _, named = unread.recap_count(system, domain, names, 'passengers')
    bare = {absolute(value) for value in FOR_COUNT.findall(system)}
    if named is not None:
        bare.add(domain[named])
    if len(bare) != 1:
        return None
    value, = bare
    return domain.index(value) if value in domain[2:] else None


def passenger_proposals(dialogue, turn, posterior):
    slot = dialogue.slots.index('passengers')
    domain, names = dialogue.domains[slot], unread.unit_names(dialogue)[slot]
    normalized = quantity.quantity_prefix(dialogue, turn)
    request = revisions.trace(normalized, turn)[0].get(slot)
    accepted = None
    buying = False
    for stamp, step in enumerate(dialogue.turns[:turn+1]):
        user, system = map(unread.preference.normalize, (step.user, step.system))
        if revisions.numeric.RESET.search(user) or unread.preference.REOPEN.search(user):
            accepted, buying = None, False
            continue
        assent = revisions._AFFIRM.search(user) and not revisions._CONFLICT.search(user)
        if PURCHASE.search(user) and not (revisions.persistent._INFO.search(user) or OPTION.search(user)):
            buying = True
        if assent and PURCHASE.search(system) and '?' in system and not OPTION.search(system):
            buying = True
        if buying and assent:
            value = manifest_count(system, domain, names)
            if value is not None:
                accepted = unread.Edit(slot, value, (0, 1), 'accepted_passenger_manifest', stamp)
        if accepted and revisions._CONFLICT.search(user) and not assent:
            accepted = None
    if accepted and request and request.turn > accepted.stamp and request.value != accepted.value:
        accepted = None
    exact = (accepted,) if accepted is not None else ()
    reader = exact if exact and posterior[slot].argmax() == accepted.value else ()
    requested = (unread.Edit(slot, request.value, (0, 1), 'explicit_passenger_request', request.turn),) if (
        request is not None and (accepted is None or accepted.value == request.value)) else ()
    return dict(zip(MODES[:3], (exact, reader, requested), strict=True))


def bags_proposal(dialogue, turn):
    slot = dialogue.slots.index('number_checked_bags')
    domain = dialogue.domains[slot]
    retained = ()
    for stamp, step in enumerate(dialogue.turns[:turn+1]):
        user = unread.preference.normalize(step.user)
        if revisions.numeric.RESET.search(user) or unread.preference.REOPEN.search(user):
            retained = ()
            continue
        for text, ending in revisions.persistent.clauses(user):
            values = {absolute(value) for pattern in CHECKED for value in pattern.findall(text)}
            if values and ending != '?' and not (OPTION.search(text) or ALLOWANCE.search(text)):
                retained = ()
                if len(values) == 1 and (value := next(iter(values))) in domain[2:]:
                    retained = (unread.Edit(slot, domain.index(value), tuple(range(len(domain))),
                                            'explicit_checked_bags', stamp),)
    return retained


def proposals(dialogue, turn, posterior):
    modes = dict.fromkeys(MODES, ())
    if dialogue.service.startswith('Flights_'):
        if 'passengers' in dialogue.slots:
            modes.update(passenger_proposals(dialogue, turn, posterior))
        if 'number_checked_bags' in dialogue.slots:
            modes['explicit_checked_bags'] = bags_proposal(dialogue, turn)
    return modes


def apply(before, current, grid, paid, protected, edits):
    return scope.apply(before, current, grid, paid, protected, edits)
