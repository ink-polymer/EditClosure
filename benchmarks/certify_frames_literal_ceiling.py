"""Bracket the exact paired-dialogue bootstrap tail of a privileged source ceiling."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil, comb, floor, isqrt

import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_frames_conditional_literals as exp


def tail_bound(differences, denominators, scale, upward):
    """Condition on the number of nonzero rounded draws and count integer sums."""
    n = len(differences)
    rounding = ceil if upward else floor
    bins = Counter(rounding(scale * x) for x in differences)
    zero = bins.pop(0, 0)
    missing = sum(d == 0 for d in denominators)
    assert all(d or v == 0 for d, v in zip(denominators, differences, strict=True))
    if not bins:
        return Fraction(1)
    active = n - zero
    max_draws = min(n, active + 9 * (isqrt(active) + 1) + 2)
    low = min(bins)
    high = max(bins)
    # P is the integer count of ordered draws among the active dialogue IDs.
    poly = np.array([1], dtype=object)
    included = favorable = 0
    for k in range(max_draws + 1):
        mult = comb(n, k) * zero ** (n-k)
        included += mult * active**k
        stop = max(0, min(len(poly), 1 - k * low))
        favorable += int(sum(poly[:stop])) * mult
        if k < max_draws:
            nxt = np.zeros(len(poly) + high - low, dtype=object)
            for value, count in bins.items():
                offset = value - low
                nxt[offset:offset + len(poly)] += poly if count == 1 else count*poly
            poly = nxt
    all_draws = n**n
    if not upward:
        favorable += all_draws - included
    invalid = missing**n
    return Fraction(max(0, favorable - invalid), all_draws - invalid)


def main():
    root = exp.ROOT
    read = exp.run.prev.read
    ceiling = read(root / "source-ceiling.json")
    rows = read(root / "rows.json")
    assert sha(root / "rows.json") == read(root / "scores.json")["rows"]
    assert ceiling["scores"] == sha(root / "scores.json")
    threshold = Fraction(1, 40*ceiling["family"])
    results = {}
    for name in ceiling["outcomes"]:
        results[name] = {}
        for a in ("fixed_plan", "rules_on_independent", "trippy_mpnet"):
            clusters = defaultdict(Fraction)
            denoms = Counter()
            for r, oracle in zip(rows, ceiling["rows"], strict=True):
                assert r["key"] == oracle["key"]
                d = r["key"][0]
                denoms[d] += r["labels"]
                f,u = r["counts"][a]
                baseline = (3*f[1]+Fraction(u[1],r["n"]))/4
                clusters[d] += Fraction(oracle["caps"][name])-baseline
            diffs = list(clusters.values())
            denominators = [denoms[d] for d in clusters]
            lower, upper = Fraction(0), Fraction(1)
            for scale in (8, 16, 32, 64):
                lower = max(lower, tail_bound(diffs, denominators, scale, True))
                if lower >= threshold:
                    break
                upper = min(upper, tail_bound(diffs, denominators, scale, False))
                if upper < threshold:
                    break
            assert lower <= upper
            results[name][a] = dict(probability_lower=floor(lower*10**12)/10**12,
                probability_upper=ceil(upper*10**12)/10**12, excludes_positive_lower=lower>=threshold,
                oracle_has_positive_lower=upper<threshold, last_resolution=scale)
    atomic_json(root / "certified-source-tail.json",dict(code=sha(__file__),ceiling=sha(root/"source-ceiling.json"),
                quantile=str(threshold),results=results,scope="Exact integer counting bounds for the paired "
                "bootstrap distribution on this particular roster, conditional on a nonzero source denominator."))
    print(results, flush=True)


if __name__ == "__main__":
    main()
