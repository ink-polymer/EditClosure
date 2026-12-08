"""Keep a confirmed flight offer when its purchase alone is deferred."""

from collections import Counter
import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_offer_binding as binding
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('purchase_only', 'same_itinerary_format', 'offer_confirmation')
PURCHASE_QUESTION = re.compile(
    r"(?:\b(?:would|do|will) you (?:like|want|wish)|^\s*(?:so )?you want) (?:me )?to "
    r"(?:proceed with )?(?:book(?:ing)?|buy(?:ing)?|purchas(?:e|ing)|reserv(?:e|ing)|"
    r"get(?:ting)? (?:the |your |these |those )?tickets?)\b[^?!]*\?")
DEFER = re.compile(
    r"^(?:(?:no|no thanks|no thank you)(?:[, ]+)?"
    r"(?:not (?:right now|at the moment|now)|that(?:'s| is) (?:fine|okay)|it(?:'s| is) (?:fine|okay))?"
    r"|not (?:right now|at the moment|now|yet)|(?:maybe )?later"
    r"|(?:no[, ]+)?i (?:don't|do not) want to (?:buy|purchase|book|reserve)"
    r"(?: (?:the |these |those )?(?:tickets?|flights?))? (?:yet|just yet|at the moment|now))$"
)
FORMAT = re.compile(r'\b(?:round[ -]trip|one[ -]way|return flights?)\b')
RESTART = re.compile(r'\b(?:another|different|new|upcoming|separate) (?:trip|itinerary|booking)\b')
OTHER_OFFER = re.compile(r'\b(?:anything else|any other flights?|other available flights?)\b')
ASK_FORMAT = re.compile(r'\b(?:find|look for|want|need|interested in|how about|what about)\b')
FOCUSED_ACCEPT = re.compile(r"\b(?:i(?:'d| would) (?:like|prefer)|i (?:prefer|want)|get me) "
                            r"(?:this|that|the) (?:flight|one|option)\b")
NAMED_ACCEPT = re.compile(r"\b(?:i(?:'d| would) (?:like|prefer)|i (?:prefer|want)|(?:please )?get me)\b")
OFFER_QUESTION = re.compile(r'\b(?:does|would|will) (?:this|that|the) flight\b|'
                            r'\b(?:airport|terminal|refund(?:able)?|stops?|layovers?)\b|'
                            r'\bwhen does (?:the|this|that) flight\b')
OFFER_ANSWER = re.compile(r'\b(?:arrival|departure|arriv\w*|depart\w*|refundable|lands?|'
                          r'airports?|terminals?|stops?|layovers?)\b')
BARE_APPROVAL = re.compile(r'^(?:perfect|great|sounds good|that sounds good|that sounds great)[.! ]*$')


def defer_kind(system, user):
    system, user = map(itinerary.normalize, (system, user))
    if not (itinerary.BOOK_QUESTION.search(system) or PURCHASE_QUESTION.search(system)):
        return None
    clauses = [part.strip(' ,') for part in re.split(r'[.!?]+', user) if part.strip(' ,')]
    if not clauses or not DEFER.fullmatch(clauses[0]):
        return None
    if len(clauses) == 1:
        return 'purchase_only'
    if (len(clauses) == 2 and FORMAT.search(clauses[1]) and ASK_FORMAT.search(clauses[1])
            and not RESTART.search(clauses[1]) and not itinerary.HEDGE.search(clauses[1])):
        return 'same_itinerary_format'
    return None


def carrier_labels(domain):
    concrete = {i: tuple(itinerary.TOKEN.findall(value)) for i, value in enumerate(domain[2:], 2)}
    short = {i: label[:-1] if len(label) > 1 and label[-1] in ('airline', 'airlines', 'airways') else label
             for i, label in concrete.items()}
    counts = Counter(short.values())
    aliases = {i: label for i, label in short.items() if counts[label] == 1}
    return concrete, aliases


def proposals(dialogue, turn, history):
    edits = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return edits
    slots = [i for i, slot in enumerate(dialogue.slots) if slot in ('airline', 'airlines')]
    if len(slots) != 1:
        return edits
    slot, = slots
    if any(paid == slot for paid, _ in history):
        return edits
    labels, aliases = carrier_labels(dialogue.domains[slot])
    offer = accepted = focused = None
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(itinerary.normalize, (item.user, item.system))
        names = itinerary.positive_values(system, labels)
        if (len(names) > 1 or itinerary.ALTERNATIVE.search(system) or itinerary.NO_OFFER.search(system)
                or itinerary.OFF_TASK.search(system)):
            offer = accepted = focused = None
        elif (len(names) == 1 and itinerary.FLIGHT.search(system)
              and (itinerary.DETAIL.search(system) or itinerary.CLOCK_TIME.search(system))
              and not itinerary.HEDGE.search(itinerary.SUITABILITY.sub('found flights', system))):
            value, = names
            if offer is None or offer[0] != value or itinerary.NEW_OFFER.search(system):
                accepted = focused = None
            offer = value, stamp
        elif itinerary.NEW_OFFER.search(system) or (names and (offer is None or names != {offer[0]})):
            offer = accepted = focused = None
        if offer is None:
            continue

        value, offered_at = offer
        named = itinerary.positive_values(user, aliases) | itinerary.positive_values(user, labels)
        changed = (itinerary.RESET.search(user) or itinerary.OFF_TASK.search(user)
                   or RESTART.search(user) or named-{value})
        deferral = defer_kind(system, user)
        if not changed and deferral and accepted is not None and stamp-accepted <= 2 and stamp-offered_at <= 4:
            edit = (Edit(slot, value, (0, 1), 'deferred_purchase_carrier', accepted),)
            if stamp == turn:
                if deferral == 'purchase_only':
                    edits['purchase_only'] = edit
                edits['same_itinerary_format'] = edits['offer_confirmation'] = edit
            # The current offer can still describe the prefix at this turn.
            # A later turn must establish its own offer.
            offer = accepted = focused = None
            continue
        if (changed or itinerary.REJECT.search(user) or itinerary.NEW_OFFER.search(user)
                or binding.OTHER.search(user) or OTHER_OFFER.search(user) or stamp-offered_at > 4):
            offer = accepted = focused = None
            continue
        if itinerary.HEDGE.search(user):
            continue
        explicit = (itinerary.POSITIVE.search(user) or itinerary.BOOK_REQUEST.search(user)
                    or FOCUSED_ACCEPT.search(user) or binding.SUITABLE.search(user)
                    or (named == {value} and NAMED_ACCEPT.search(user)))
        after_answer = (focused is not None and stamp-focused <= 2 and OFFER_ANSWER.search(system)
                        and BARE_APPROVAL.fullmatch(user.strip()))
        if explicit and stamp-offered_at <= 3:
            accepted = stamp
        if stamp == turn and after_answer:
            edits['offer_confirmation'] = (Edit(slot, value, (0, 1), 'answered_offer_confirmation', stamp),)
        if OFFER_QUESTION.search(user) and stamp-offered_at <= 2:
            focused = stamp
    return edits
