"""Recover an unread carrier from an explicit preference or an accepted option."""

from dataclasses import replace
import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_unread_commitment as unread
from .edit_closure_dialogue import ANY


MODES = ('indifference', 'agreement', 'joint_intent')
ANY_AIRLINE = re.compile(r"\b(?:from|with|on|via) any airline\b")
NO_PREFERENCE = re.compile(r"\b(?:i (?:don't|do not)(?: really)? care|(?:it )?(?:doesn't|does not) matter) "
                           r"(?:(?:which|what) airline\b|(?:about )?(?:the )?airline\b)|"
                           r"\bno (?:carrier|airline) preference\b")
RESTRICTION = re.compile(r"\b(?:not|never|don't|won't|except|excluding|rather than)\b")
AGREEMENT = re.compile(r"^(?:that|this|it)'s (?:fine|perfect|great|good|okay|ok)\b|"
                       r'^sounds? (?:good|great|fine|all right|alright)(?: to me)?\b')
FAREWELL = re.compile(r"^no(?:pe)?[,]?\s+(?:(?:thanks|thank you)|that(?:'s| is| will be| would be) all)[.! ]*$")
OFFER_MORE = re.compile(r'\b(?:anything else|something else|further assist|any further help)\b')
CHOICE = re.compile(r"\b(?:i (?:want|choose|prefer|will take|would like)|i'd like) (?:the )?"
                    r'([a-z]+(?: [a-z]+){0,3}?) (?:flight|tickets?)\b')


def proposals(dialogue, turn, history):
    edits = {mode: [] for mode in MODES}
    if not dialogue.service.startswith('Flights_') or 'airlines' not in dialogue.slots:
        return edits
    slot = dialogue.slots.index('airlines')
    if any(i == slot for i, _ in history):
        return edits
    domain = dialogue.domains[slot]
    named = {i: tuple(itinerary.TOKEN.findall(value)) for i, value in enumerate(domain[2:], 2)}
    aliases = {}
    for i, words in named.items():
        full = ' '.join(words)
        aliases.setdefault(full, set()).add(i)
        if len(words) > 1 and words[-1] in ('airline', 'airlines', 'airways'):
            aliases.setdefault(' '.join(words[:-1]), set()).add(i)
    rewritten, indifferent = [], None
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(itinerary.normalize, (item.user, item.system))
        choice = {i for match in CHOICE.finditer(user) for i in aliases.get(match[1], ())}
        if NO_PREFERENCE.search(user) or (ANY_AIRLINE.search(user) and not RESTRICTION.search(user)):
            indifferent = stamp
        elif choice or itinerary.positive_values(user, named):
            indifferent = None
        if itinerary.RESET.search(user):
            indifferent = None
        # Normalize only whole agreement cues. A later rejection or hedge is
        # preserved for the itinerary gate to interpret.
        if agreement := AGREEMENT.match(user):
            user = 'That sounds good' + user[agreement.end():]
        elif FAREWELL.search(user) and OFFER_MORE.search(system) and itinerary.FLIGHT.search(system) is None:
            user = 'Thank you.'
        elif len(choice) == 1 and not itinerary.HEDGE.search(user) and not itinerary.REJECT.search(user):
            value, = choice
            if itinerary.positive_values(system, named) == {value}:
                user = 'I accept that flight. '+user
        alternate = replace(item, user=user)
        rewritten.append(alternate)
    visible = replace(dialogue, turns=tuple(rewritten))
    accepted = itinerary.carrier_evidence(visible, turn)['committed_fill'].get(slot)
    if indifferent is not None and ANY in domain and accepted is None:
        edits['indifference'] = [unread.Edit(slot, domain.index(ANY), (0,), 'explicit_carrier_indifference', indifferent)]
    if accepted is not None:
        prior = (0, domain.index(ANY)) if ANY in domain else (0,)
        edits['agreement'] = [unread.Edit(slot, accepted, prior, 'accepted_carrier_intent', turn)]
    edits['joint_intent'] = [*edits['indifference'], *edits['agreement']]
    return edits
