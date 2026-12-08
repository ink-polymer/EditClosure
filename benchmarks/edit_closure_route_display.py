"""Project a new COPY endpoint to the complete name returned by its paid field."""

from .edit_closure_entities import NULLS


def project(before, state, plan, field, response):
    """Require a shared paid binding and an exact directional name prefix."""
    domain = field[0]
    if (domain not in range(3) or plan[domain] != field or state[domain] != response
            or plan[3] == plan[4] == field):
        return state
    output = list(state)
    for role in (3, 4):
        name = state[role]
        peer = state[7-role]
        if (before[role] in NULLS and plan[role] == field and name not in NULLS
                and len(name.split()) >= 3 and response.startswith(name+' ')
                and response != peer):
            output[role] = response
    return tuple(output)
