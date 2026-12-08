"""Persist licensed restaurant budget changes through the reservation phase."""

from dataclasses import dataclass
import re

from . import edit_closure_sgd_restaurant_price as price
from .edit_closure_dialogue import ANY
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('scoped_expensive', 'scoped_expensive_route', 'plus_release', 'plus_tolerance', 'plus_tolerance_route')
ROUTED = ('scoped_expensive_route', 'plus_tolerance_route')
SEARCH = re.compile(r'\b(?:find|look(?:ing)? for|search for|suggest|recommend|get)\b')
MEAL = re.compile(r'\b(?:restaurants?|dinner|lunch|some(?:thing|where) to eat|places? to eat|food|meals?)\b')
SEPARATE_TIER = re.compile(r"^\s*(?:something|somewhere|a place|a restaurant)\s+(?:(?:that(?:'s| is))\s+)?"
                           r"(?:pricey|expensive)\s*$")
WILLING = re.compile(r'\b(?:willing|happy|prepared) to (?:pay|spend) (?:a little |a bit )?more for '
                     r'(?:a |the )?(?:fancy|nice|good|great|special) (?:meal|dinner|lunch|restaurant)\b')
TOLERANCE = re.compile(r"\b(?:it )?(?:doesn't|does not) matter if (?:it|the place|the restaurant)(?:'s| is) "
                       r"(?:pricey|expensive)\b")
POSITIVE_RESULT = re.compile(r'\b(?:found|located|matched|there (?:is|are))\b[^.?!]*\b(?:restaurants?|options?)\b')
BAD_RESULT = re.compile(r"\b(?:no|not|zero|none|couldn't|could not|unable)\b")


@dataclass(frozen=True)
class Claim:
    edit: Edit
    receipts: tuple


def expensive_request(user, allow_tolerance):
    if not MEAL.search(user) or not SEARCH.search(user):
        return None
    if allow_tolerance and TOLERANCE.search(user):
        rest = TOLERANCE.sub('', user)
        if not price.RELAX.search(rest) and not price.preference.QUALIFIER.search(rest):
            return 'tolerance'
    if price.RELAX.search(user) or price.preference.QUALIFIER.search(user):
        return None
    for clause in price.preference.CLAUSE.split(user):
        if not price.UNCERTAIN.search(clause) and SEPARATE_TIER.fullmatch(clause):
            return 'scoped_expensive'
        willingness = WILLING.search(clause)
        if willingness and not price.UNCERTAIN.search(WILLING.sub('', clause)):
            return 'scoped_expensive'
    return None


def budget_claim(dialogue, turn, slot, *, allow_release, allow_tolerance):
    domain = dialogue.domains[slot]
    codes = {tier: domain.index(value) for tier, aliases in price.TIERS.items() for value in aliases if value in domain[2:]}
    if ANY in domain:
        codes[ANY] = domain.index(ANY)
    active = None
    acknowledged = False
    receipts = []
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(price.preference.normalize, (item.user, item.system))
        if active:
            tier, source, event = active
            if 'price_range' in item.earlier_call:
                if source == 'release':
                    active, acknowledged = None, False
                else:
                    acknowledged = True
                    receipts.append((slot, stamp))
            elif source == 'release' and stamp-event <= 2:
                if any(POSITIVE_RESULT.search(clause) and not BAD_RESULT.search(clause)
                       for clause in price.preference.CLAUSE.split(system)):
                    acknowledged = True
        if price.preference.RESET.search(user) or price.preference.REOPEN.search(user):
            active, acknowledged = None, False
            receipts.clear()
        direct = price.price_change(user)
        indirect = expensive_request(user, allow_tolerance)
        if direct is None and indirect is None:
            continue
        if indirect and (direct is None or direct[0] is None):
            change = 'expensive', indirect
        else:
            name, _ = direct
            release = allow_release and active and acknowledged and active[0] not in ('', ANY)
            change = name, 'release' if name == ANY and release else 'original'
        name, source = change
        if active and active[0] == name and source == 'original':
            continue
        active = (name, source, stamp) if name in codes else None
        acknowledged = False
        receipts.clear()
    if active is None or not acknowledged or active[1] == 'original':
        return None
    value, source, stamp = active
    code = codes[value]
    if source == 'release':
        priors = tuple(range(2, len(domain)))
    else:
        priors = tuple(j for j in range(len(domain)) if j != code)
    return Claim(Edit(slot, code, priors, source, stamp), tuple(receipts))


def proposals(dialogue, turn):
    result = dict.fromkeys(MODES)
    if not dialogue.service.startswith('Restaurants_') or 'price_range' not in dialogue.slots:
        return result
    slot = dialogue.slots.index('price_range')
    result['scoped_expensive'] = result['scoped_expensive_route'] = budget_claim(
        dialogue, turn, slot, allow_release=False, allow_tolerance=False)
    result['plus_release'] = budget_claim(dialogue, turn, slot, allow_release=True, allow_tolerance=False)
    result['plus_tolerance'] = result['plus_tolerance_route'] = budget_claim(
        dialogue, turn, slot, allow_release=True, allow_tolerance=True)
    return result
