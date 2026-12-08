"""Recover missing route plans from visible, typed earlier taxi requests."""

from dataclasses import dataclass
from itertools import product
import re

import numpy as np

from .edit_closure_entities import canonical
from .edit_closure_replan import mode_name, role_tag


PAIR = re.compile(r'\bfrom\s+([^!?;\n]{1,110}?)\s+to\s+([^!?;\n]{1,144})', re.I)
STOP = re.compile(r'[,;.!?]|\s+(?:please|can you|could you|would you|tell me|let me|i (?:want|need)|and (?:what|also|then|please|give|tell|check|let))\b', re.I)
CORRECTION = re.compile(r'\b(?:instead|actually|change|switch|rather)\b', re.I)
ENDPOINT = re.compile(r'\b(?:from|to|pickup|pick me up|dropoff|drop me off|destination|departure)\b', re.I)
UNBOUND = {'there', 'here', 'somewhere', 'it', 'my location', 'destination', 'that place'}


def route_pair(text):
    for match in reversed(list(PAIR.finditer(text))):
        a, b = (canonical(STOP.split(chunk, maxsplit=1)[0]) for chunk in match.groups())
        if a and b and a != b and a not in UNBOUND and b not in UNBOUND and max(len(a.split()), len(b.split())) <= 17:
            return a, b
    return None


def visible_routes(dialogue, messages):
    """Use an act's type after its timestamp and the requester's public words."""
    latest, requester = None, ''
    result = {}
    for turn, message in zip(dialogue['turns'], messages, strict=True):
        stamp = int(turn['turn_id'])
        if turn['speaker'] == 'USER':
            if latest is not None:
                result[stamp] = latest
            requester = turn['utterance']
        if any(str(act[1]).casefold() == 'taxi' for act in message['dialog_act']):
            pair = route_pair(requester)
            if pair is not None:
                latest = pair
            elif CORRECTION.search(requester) and ENDPOINT.search(requester):
                latest = None
    return result


def literal_match(mention, text):
    return bool(mention) and ' '+mention+' ' in ' '+text+' '


@dataclass(frozen=True)
class RouteOverlay:
    recovered: dict
    visible: dict
    boost: float

    def augment(self, example, scenarios, available, priors, activity, source):
        key, time = example.dialogue.key, example.turn.timestamp
        pair = self.recovered.get((key, time))
        if pair is None:
            return scenarios, activity, source
        by_role = []
        for literal in pair:
            fields = []
            for h in available:
                public = example.dialogue.public[h]
                stable_mode = mode_name(h, priors)
                if literal in public.text_mentions or literal == stable_mode:
                    fields.append((1.25, h))
                elif literal_match(literal, self.visible[key, h[1]]):
                    fields.append((.65, h))
            alternatives = [(1., literal)]
            if fields:
                alternatives.append(max(fields, key=lambda row: (row[0], row[1][1])))
            by_role.append(alternatives)
        venues = {}
        for plan, mass in sorted(scenarios.items(), key=lambda item: -item[1]):
            venues.setdefault(plan[:3], mass)
            if len(venues) == 8:
                break
        recovered = dict(scenarios)
        for venue, weight in venues.items():
            for (a, pickup), (b, dropoff) in product(*by_role):
                if pickup == dropoff:
                    continue
                plan = venue+(pickup, dropoff)
                recovered[plan] = max(recovered.get(plan, 0.), self.boost*weight*a*b)
        active = np.array(activity, copy=True)
        categories = np.array(source, copy=True)
        active[3:] = np.maximum(active[3:], .9)
        for role, choices in enumerate(by_role):
            evidence = np.zeros(categories.shape[1])
            for weight, binding in choices:
                evidence[role_tag(binding)] += weight
            categories[role] = .3*categories[role]+.7*evidence/evidence.sum()
        return recovered, active, categories
