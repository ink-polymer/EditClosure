"""Choose a single hotel read using the active room commitment and public receipts."""

import re

from . import edit_closure_sgd_channel_dominance as dominance
from . import edit_closure_sgd_room_ownership as rooms


MODES = ('room_only', 'logged_values', 'current_star')
EDIT_MODE = 'cross_service_clear'
STAR = re.compile(rf'(?<![\w.\-/])({rooms.NUMBER})[- ]stars?\b')
HEDGE = re.compile(r'\b(?:or|between|at (?:least|most)|if|unless|maybe|not|might|whether)\b')
STAR_REQUEST = re.compile(r'\b(?:like|want|need|find|look(?:ing)? for|something with|how about|what about)\b')


def star_values(text):
    return {rooms.CARDINALS.get(v, v) for v in STAR.findall(text)}


def evidence(dialogue, turn, history, incumbent):
    """Use only the visible prefix and address names, with causal receipt timestamps."""
    claims = rooms.proposals(dialogue, turn, history)[EDIT_MODE]
    if not claims or claims[0].value < 2 or claims[0].slot != history[incumbent][0]:
        return {}, {}
    room, = claims
    terminal = {room.slot: room.value}
    normalize = rooms.revisions.preference.normalize
    star = dialogue.slots.index('star_rating') if 'star_rating' in dialogue.slots else None
    receipts = {}
    for paid, stamp in map(tuple, history):
        system = normalize(dialogue.turns[stamp].system)
        domain = dialogue.domains[paid]
        if paid == room.slot and stamp:
            earlier = rooms.proposals(dialogue, stamp-1, ())[EDIT_MODE]
            stated = rooms.room_values(system)
            if (earlier and earlier[0].value >= 2 and earlier[0].stamp == stamp-1
                    and earlier[0].source != 'user_singular_room'
                    and (not stated or stated == {domain[earlier[0].value]})):
                receipts[paid, stamp] = earlier[0].value
        elif paid == star:
            values = set()
            for sentence in re.split(r'(?<=[.!?])\s+', system):
                if not sentence.endswith('?') and not HEDGE.search(sentence):
                    values.update(star_values(sentence))
            if (code := rooms.single(values, domain)) is not None:
                receipts[paid, stamp] = code

    target = terminal.copy()
    user = normalize(dialogue.turns[turn].user)
    if star is not None and not HEDGE.search(user) and STAR_REQUEST.search(user):
        if (code := rooms.single(star_values(user), dialogue.domains[star])) is not None:
            target[star] = code
    return {'room_only': terminal, 'logged_values': terminal, 'current_star': target}, receipts


def routes(tables, grid, history, incumbent, margin, claims, receipts):
    """Apply the existing worst-case channel rule to each evidence level."""
    return {mode: dominance.choose(tables, grid, history, incumbent, claims.get(mode, {}),
                                   {} if mode == 'room_only' else receipts, margin) for mode in MODES}
