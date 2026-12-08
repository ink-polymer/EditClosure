"""Complete venue values from public evidence and close the shared address group."""

from .edit_closure_act_alias_guard import alias, route
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize, opening
from .edit_closure_venue_evidence import score


def proposals(prefix, fields, lines, extractor, models):
    """Require an independently typed, ranked name and an exact legal address."""
    best = score(extractor, models, prefix, depth=1)
    choices = []
    for domain, results in enumerate(best):
        name = results[0].name
        types = {i for i, vocab in enumerate(extractor.venue_counts) if name in vocab}
        matches = tuple(q for q in fields if route.names.mentions(lines[q[1]], name))
        if (types == {domain} and {q[0] for q in matches} == {domain}
                and route.guard.name_witness(lines, name)):
            choices.append((domain, name, tuple(sorted(matches, key=lambda q: -q[1]))))
    return tuple(choices)


def apply(event, original, choices, lines, vocab, *, allow_unwitnessed=False):
    state = original
    for domain, name, addresses in choices:
        raw = materialize(state.world, event.field, event.response)
        output = state.render(raw)
        plan = state.world.plan
        atom, old = plan[domain], output[domain]
        if old in NULLS or old == name or alias(old, name):
            continue
        linked = {i for i, a in enumerate(plan) if a == atom} if isinstance(atom, tuple) else {domain}
        if any(i in linked for i, _, _ in state.renderings):
            continue
        if any(i < 3 and i != domain for i in linked):
            continue
        if isinstance(atom, tuple) and atom[0] != domain:
            continue
        if atom == event.field and addresses[0] != atom:
            observed_open = opening(state.world) == atom and old == event.response
            if not observed_open:
                continue
        witness = route.guard.name_witness(lines, old)
        types = {i for i, names in enumerate(vocab) if old in names}
        paid_noise = atom == event.field and opening(state.world) == atom and not witness
        wrong_type = types and domain not in types and linked == {domain}
        if not (paid_noise or (allow_unwitnessed and (not witness or wrong_type))):
            continue
        for address in addresses:
            if address == event.field and name != event.response and not paid_noise:
                continue
            bindings = tuple((address, name) if i in linked else (a, value)
                             for i, (a, value) in enumerate(zip(plan, raw, strict=True)))
            closed = route.public.closed(event, bindings)
            if closed is None or route.public.source_signature(closed) != route.public.source_signature(state.world):
                continue
            repaired = AliasedWorld(closed, state.renderings)
            expected = tuple(name if i in linked else v for i, v in enumerate(output))
            if repaired.render(materialize(closed, event.field, event.response)) != expected:
                raise ValueError('Venue completion changed an unrelated slot')
            state = repaired
            break
    return state
