"""Switch closed English reads only under matched clean and COPY response laws."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Law:
    nominal: tuple
    uniform_states: Counter
    uniform_sources: tuple

    @classmethod
    def from_table(cls, table, alphabet, proposed):
        if len(set(alphabet)) != len(alphabet) or not alphabet or set(table) != set(alphabet) | {proposed}:
            raise ValueError('The public response law does not match the original read alphabet')
        outcomes = [table[value] for value in alphabet]
        states = Counter(state for state, _ in outcomes)
        sources = tuple(Counter(signature[i] for _, signature in outcomes) for i in (0, 1))
        return cls(table[proposed], states, sources)

    @property
    def size(self):
        return self.uniform_states.total()

    def uniform_mass(self, state):
        return Fraction(self.uniform_states[state], self.size)


def same_copy(left, right):
    """Equality of both COPY marginals preserves expected hits for any source labels."""
    for a, b in zip(left.uniform_sources, right.uniform_sources, strict=True):
        if any(a[s]*right.size != b[s]*left.size for s in a.keys() | b.keys()):
            return False
    return True


def choose(laws, incumbent):
    if incumbent not in laws:
        return incumbent
    original = laws[incumbent]
    state, _ = original.nominal
    selected, score = incumbent, original.uniform_mass(state)
    for address, law in laws.items():
        if law.nominal != original.nominal or not same_copy(original, law):
            continue
        improved = law.uniform_mass(state)
        if improved > score:
            selected, score = address, improved
    return selected
