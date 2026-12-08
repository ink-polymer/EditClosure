"""Distinguish confirmed singular room bookings from unrelated hotel star counts."""

import re

from . import edit_closure_sgd_count_revisions as counts
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('singular_fill', 'singular_overwrite', 'star_count_clear', 'accepted_room_count')
ROOM = re.compile(r'\b(?:rooms?|bedrooms?)\b')
SINGULAR = re.compile(r'\b(?:i (?:want|would like|need) to |we (?:want|would like|need) to |'
                      r'please |(?:can|could|would) you )(?:book|reserve) (?:just )?a (?:hotel )?room\b')
BOOKING = re.compile(r'\b(?:book(?:ing)?|reserv(?:e|ing))\b|\bmak(?:e|ing) (?:a |the )?(?:booking|reservation)\b')
RECAP = re.compile(r'\b(?:is (?:that|this) correct|please confirm|does (?:that|this) sound right)\b')
UNCERTAIN = re.compile(r'\b(?:or|if|whether|unless|might|maybe|not|never|cancel|different)\b')
RELATIVE = re.compile(r'\b(?:more|less|fewer|another|additional)\b')
CANCEL = re.compile(r'\bcancel\s+(?:the |this |my |our )?(?:booking|reservation)\b')


def proposals(dialogue, turn, history):
    result = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Hotels_') or 'number_of_rooms' not in dialogue.slots:
        return result
    slot = dialogue.slots.index('number_of_rooms')
    domain = dialogue.domains[slot]
    if '1' not in domain[2:]:
        return result

    room_terms = unread.unit_names(dialogue)[slot] | {'room', 'rooms'}
    star_terms = {'star', 'stars'}
    pending, confirmed, recap = None, None, None
    active, own_count = False, False
    stars = set()
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(counts.preference.normalize, (item.user, item.system))
        if counts.numeric.RESET.search(user) or counts.preference.REOPEN.search(user) or CANCEL.search(user):
            pending = confirmed = recap = None
            active = own_count = False
            stars.clear()
        accepted = counts._AFFIRM.search(user) and not counts._CONFLICT.search(user)
        if (BOOKING.search(user) and not UNCERTAIN.search(user)
                or accepted and BOOKING.search(system) and '?' in system and not UNCERTAIN.search(system)):
            active = True
        exact, _ = unread.recap_count(user, domain, room_terms, 'number_of_rooms')
        if exact or ROOM.search(user) and RELATIVE.search(user):
            pending = confirmed = recap = None
            own_count = True
        elif (SINGULAR.search(user) and not UNCERTAIN.search(user) and not RELATIVE.search(user) and not own_count):
            pending = stamp
        if active and accepted and not exact and RECAP.search(system) and not UNCERTAIN.search(system):
            has_count, stated = unread.recap_count(system, domain, room_terms, 'number_of_rooms')
            if has_count:
                own_count = True
                pending = confirmed = None
                recap = (stated, stamp) if stated is not None else None
            elif pending is not None and BOOKING.search(system):
                confirmed, pending = stamp, None
        for phrase in (user, system):
            _, value = unread.recap_count(phrase, domain, star_terms, 'star_rating')
            if value is not None:
                stars.add(value)

    if confirmed is not None:
        singular = domain.index('1')
        result['singular_fill'] = (unread.Edit(slot, singular, (0,), 'confirmed_singular_room', confirmed),)
        prior = (0, *(i for i in range(2, len(domain)) if i != singular))
        result['singular_overwrite'] = (unread.Edit(slot, singular, prior, 'confirmed_singular_room', confirmed),)
    elif active and stars and pending is None and not own_count and not any(i == slot for i, _ in history):
        if not any(slot in item.earlier_call for item in dialogue.turns[:turn+1]):
            result['star_count_clear'] = (unread.Edit(slot, 0, tuple(sorted(stars)), 'star_count_is_not_room_count', turn),)
    if recap is not None:
        value, stamp = recap
        if not any(i == slot and called >= stamp for i, called in history):
            prior = tuple(i for i in range(len(domain)) if i != value)
            result['accepted_room_count'] = (unread.Edit(slot, value, prior, 'accepted_room_count', stamp),)
    return result
