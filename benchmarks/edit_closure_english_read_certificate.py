"""Conditional one-read guarantees on publicly supported terminal states."""

from fractions import Fraction

from .edit_closure_english_read_dominance import same_copy
from .edit_closure_english_output_support import compatible


def certify(original, alternative, possible_clean, restrictions):
    """Return the supported mixture gain bound, or zero if a switch is unsafe.

    The reference must accept only supported states, the clean incumbent
    outcome must be in possible_clean, and the alternative's nomination must
    identify its factual outcome. COPY guarantees apply to all source labels.
    """
    nominal, signature = alternative.nominal
    if (not restrictions or not possible_clean or not compatible(nominal, restrictions)
            or not same_copy(original, alternative)
            or any(source != signature or (state != nominal and compatible(state, restrictions))
                   for state, source in possible_clean)):
        return Fraction(0)

    states = original.uniform_states.keys() | alternative.uniform_states.keys() | {nominal}
    deltas = [alternative.uniform_mass(v)-original.uniform_mass(v)
              for v in states if compatible(v, restrictions)]
    if min(deltas) < 0:
        return Fraction(0)
    # Score improvement for the union of supported states. Every subset is
    # nondecreasing, but a particular reference can still have zero gain.
    clean_gain = int(all(state != nominal for state, _ in possible_clean))
    return (3*clean_gain + sum(deltas))/4
