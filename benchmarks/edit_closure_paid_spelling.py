"""Keep a near-identical observation when repairing a shared paid venue value."""

from . import edit_closure_paid_consensus as consensus


def one_edit_token(left, right):
    """Match one insertion, deletion, substitution, or adjacent transposition."""
    if min(len(left), len(right)) < 5 or not (left.isalpha() and right.isalpha()):
        return False
    if len(left) == len(right):
        mismatches = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
        if len(mismatches) == 1:
            return True
        if len(mismatches) == 2:
            i, j = mismatches
            return j == i + 1 and left[i] == right[j] and left[j] == right[i]
        return False
    shorter, longer = sorted((left, right), key=len)
    if len(longer) != len(shorter) + 1:
        return False
    first = next((i for i in range(len(shorter)) if shorter[i] != longer[i]), len(shorter))
    return shorter[first:] == longer[first + 1:]


def nearby_name(observed, proposed):
    """Require identical token alignment apart from a single long alphabetic word."""
    if not observed or not proposed:
        return False
    original, replacement = observed.split(), proposed.split()
    if len(original) != len(replacement) or len(original) < 3:
        return False
    difference = [(a, b) for a, b in zip(original, replacement, strict=True) if a != b]
    return len(difference) == 1 and one_edit_token(*difference[0])


def correct(event, plan, candidate, lines):
    if nearby_name(event.response, candidate):
        return plan
    return consensus.correct(event, plan, candidate, lines)
