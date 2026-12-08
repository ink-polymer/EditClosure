"""Retain a confirmed carrier across booking and handoff phases."""

from dataclasses import replace
import re

from . import edit_closure_sgd_airline_choice as choice
from . import edit_closure_sgd_carrier_intent as intent
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('retained_fill', 'retained_replace', 'linked_fill', 'linked_replace')
POSITIVE_ELLIPSIS = re.compile(r"^\s*(?:(?:this|that|it)(?: flight)? )?sounds? (?:perfect|right|great|good)"
                              r"(?: (?:to|for) me)?[.! ]*$")
OPTION_QUESTION = re.compile(r"\b(?:would|do) you (?:like|want) to fly\b[^.?!]*\?")
PICK_ACK = re.compile(r"^\s*(?:yes(?: please)?|ok(?:ay)?|sure|that(?:'s| is) (?:fine|good))[.! ]*$")
PURCHASE_QUESTION = re.compile(r'\b(?:need|want) (?:me to (?:book|buy) )?(?:a |the |your )?(?:tickets?|booking)\b[^.?!]*\?')
DECLINE_PURCHASE = re.compile(r"^\s*(?:(?:no|nope)[,.! ]*|not (?:now|right now|yet)[.! ]*|"
                              r"(?:no|do not) need (?:for )?(?:a |the )?tickets?[.! ]*|"
                              r"(?:no|nope)[, ]+(?:not (?:now|right now|yet)|thanks|thank you)[.! ]*)\s*$")
FOLLOW_UP = re.compile(r'\b(?:anything else|something else|further assist|any further help)\b')
DISMISS = re.compile(r"^\s*(?:no|nope)[,.! ]+(?:(?:thanks|thank you)(?: for (?:your help|the information))?|"
                     r"that(?:'s| is| will be) (?:it|all)(?:[,.! ]*(?:thanks|thank you)(?: for your help)?)?)[.! ]*$")


def proposals(dialogue, turn, history):
    output = dict.fromkeys(MODES, ())
    slots = [i for i, s in enumerate(dialogue.slots) if s in ('airline', 'airlines')]
    if not dialogue.service.startswith('Flights_') or len(slots) != 1:
        return output
    slot, = slots
    domain = dialogue.domains[slot]
    labels = {i: tuple(choice.flight.TOKEN.findall(v)) for i, v in enumerate(domain[2:], 2)}
    strict = linked = None
    transcript = []
    for at, item in enumerate(dialogue.turns[:turn+1]):
        system, user = map(choice.flight.normalize, (item.system, item.user))
        settled = ((choice.flight.BOOK_QUESTION.search(system) or PURCHASE_QUESTION.search(system))
                   and DECLINE_PURCHASE.fullmatch(user)) or (FOLLOW_UP.search(system) and DISMISS.fullmatch(user))
        named = choice.flight.positive_values(user, labels)
        offered = choice.flight.positive_values(system, labels)
        reset = (choice.flight.RESET.search(user) or choice.MORE.search(user) or choice.flight.NEW_OFFER.search(user)
                 or (choice.flight.REJECT.search(user) and not settled))
        if reset or (named and len(named) != 1):
            strict = linked = None
        if named:
            strict = strict if strict is not None and named == {strict.value} else None
            linked = linked if linked is not None and named == {linked.value} else None
        if len(offered) > 1 or (choice.flight.NEW_OFFER.search(system) and offered):
            strict = linked = None
        if offered:
            strict = strict if strict is not None and offered == {strict.value} else None
            linked = linked if linked is not None and offered == {linked.value} else None

        if intent.NO_PREFERENCE.search(user) and intent.ANY in domain:
            strict = linked = Edit(slot, domain.index(intent.ANY), (0,), 'explicit_carrier_indifference', at)
        if settled:
            transcript.append(replace(item, user='thank you'))
            continue
        explicit_approval = (POSITIVE_ELLIPSIS.fullmatch(user) or (OPTION_QUESTION.search(system)
                            and len(offered) == 1 and PICK_ACK.fullmatch(user)))
        transcript.append(replace(item, user='that flight sounds good' if explicit_approval else item.user))
        if reset:
            continue
        visible = replace(dialogue, turns=tuple(transcript))
        fresh = choice.proposals(visible, at)
        direct = fresh['confirmed_option']
        if not direct and (value := choice.flight.carrier_evidence(visible, at)['followup_fill'].get(slot)) is not None:
            direct = (Edit(slot, value, (0, 1), 'affirmed_carrier', at),)
        older = choice.handoff.proposals(visible, at, [address for address in history if address[1] <= at])['linked_handoff']
        handoff = fresh['answered_handoff'] or older
        if fresh['answered_handoff'] and older and fresh['answered_handoff'][0].value != older[0].value:
            handoff = ()
        if direct:
            strict = linked = direct[0]
        elif handoff:
            linked = handoff[0]

    for label, edit in (('retained', strict), ('linked', linked)):
        if edit is not None:
            output[label+'_fill'] = (edit,)
            output[label+'_replace'] = (replace(edit, prior=tuple(i for i in range(len(domain)) if i != edit.value)),)
    return output
