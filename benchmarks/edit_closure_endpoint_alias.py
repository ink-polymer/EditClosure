"""Learn endpoint-specific renderings while preserving closed COPY assignments."""

from collections import defaultdict
from dataclasses import dataclass
import re

from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, TAXI, canonical
from .edit_closure_open_replan import materialize
from .edit_closure_route_resilience import normalized_route
from .edit_closure_transport_intent import STATION_QUERY, TAXI_BOOK, VEHICLE_INFO


QUALIFIER = re.compile(r'\(([^()]*)\)')
MIN_DIALOGUES = 2


def qualified_endpoints(prefix):
    """Accept only an explicit taxi request with a unique literal qualifier per name."""
    if not prefix:
        return ()
    route = normalized_route(prefix, prefix[-1][0])
    if route is None:
        return ()
    stamp, names = route
    line = next(line for turn, _, line in prefix if turn == stamp)
    if not (TAXI.search(line) or TAXI_BOOK.search(line) or VEHICLE_INFO.search(line)) or STATION_QUERY.search(line):
        return ()
    found = tuple(canonical(match[1]) for match in QUALIFIER.finditer(line))
    proposals = []
    if names[0] == names[1]:
        return ()
    for slot, name in enumerate(names, 3):
        suffixes = {s for s in found if len(s.split()) >= 2 and name.endswith(' '+s)}
        if len(suffixes) == 1:
            suffix, = suffixes
            proposals.append((slot, name, suffix))
    return tuple(proposals)


def fit(samples):
    """Keep identity observations and contradictory labels as counterevidence."""
    evidence = defaultdict(lambda: defaultdict(set))
    for dialogue, prefix, reference in samples:
        for slot, name, qualifier in qualified_endpoints(prefix):
            labels = reference[slot]
            key = slot, name, qualifier
            # Empty, ambiguous or incompatible labels must prevent a rewrite.
            label = next(iter(labels)) if len(labels) == 1 else None
            evidence[key][label].add(dialogue)
    catalog, rows = {}, []
    for key, labels in sorted(evidence.items()):
        slot, name, qualifier = key
        for label, dialogues in sorted(labels.items(), key=lambda item: item[0] or ''):
            rows.append({'slot': slot, 'surface': name, 'qualifier': qualifier, 'label': label,
                         'dialogues': sorted(dialogues)})
        if len(labels) == 1:
            (label, dialogues), = labels.items()
            if (label is not None and label not in NULLS and label != name
                    and label.endswith(' '+qualifier) and len(dialogues) >= MIN_DIALOGUES):
                catalog[key] = label
    return catalog, rows


@dataclass(frozen=True)
class EndpointAliases:
    changes: tuple

    @classmethod
    def prepare(cls, prefix, catalog):
        changes = []
        for key in qualified_endpoints(prefix):
            slot, name, _ = key
            target = catalog.get(key)
            if target is not None:
                changes.append((slot, name, target))
        return cls(tuple(changes))

    def apply(self, event, response, plan):
        if not self.changes:
            return plan
        raw = materialize(plan.world, event.field, response)
        shown = plan.render(raw)
        changes = {slot: (slot, raw[slot], target) for slot, name, target in self.changes if shown[slot] == name}
        if not changes:
            return plan
        # This changes the endpoint rendering only. The shared value and even
        # the paid address's noisy materialization remain in the original world.
        retained = tuple(item for item in plan.renderings if item[0] not in changes)
        return AliasedWorld(plan.world, (*retained, *changes.values()))


@dataclass(frozen=True)
class EndpointEdits:
    parent: object
    aliases: EndpointAliases

    def apply(self, event, response, plan):
        return self.aliases.apply(event, response, self.parent.apply(event, response, plan))


@dataclass(frozen=True)
class EndpointCandidate:
    """Compose with the frozen native candidate protocol without changing its selector."""

    parent: object
    catalog: dict

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        address, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        return address, EndpointEdits(edits, EndpointAliases.prepare(prefix, self.catalog))
