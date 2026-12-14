"""Recompute published multi-read DMR comparisons from frozen score rows."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_CEILING, localcontext
from functools import lru_cache
from math import ceil, isclose, log

import numpy as np
from scipy.special import logsumexp


METRICS = ("joint_copy_state", "source_type", "exact_address")
CHANNELS = ("truthful", "iid25")
GRID = np.unique([*np.exp2(np.arange(-5., 17., .5)), 1, 2, 3, 4, 5, 8, 12, 16, 32, 64, 128, 256, 512])
SCORE_ERROR = Decimal("2e-12")


def certifies_upper(differences, denominators, slope, endpoint, family):
    """Bound the upper tail with outward-rounded dialogue contributions."""
    dialogues = len(differences)
    with localcontext() as context:
        context.prec = 70
        context.rounding = ROUND_CEILING
        terms = Counter(d + (SCORE_ERROR - endpoint / 100) * n
                        for d, n in zip(differences, denominators, strict=True))
        mgf = sum((slope * v).exp().next_plus() * count for v, count in terms.items()) / dialogues
        if mgf >= 1:
            return False
        tail = Decimal(1)
        remaining = dialogues
        while remaining:
            if remaining % 2:
                tail *= mgf
            remaining //= 2
            if remaining:
                mgf *= mgf
        return tail * 40 * family < 1


def upper(differences, denominators, family):
    dialogues = len(differences)
    with localcontext() as context:
        context.prec = 70
        context.rounding = ROUND_CEILING
        support = max(100 * (d / n + SCORE_ERROR) for d, n in zip(differences, denominators, strict=True))
    d = np.asarray(differences, dtype=float)
    n = np.asarray(denominators, dtype=float)
    (values, counts), frequencies = np.unique(np.stack([d, n]), axis=1, return_counts=True)
    low, high = min(d / n), float(support) / 100

    def optimize(endpoint):
        logs = dialogues * (logsumexp(GRID[:, None] * (values - endpoint * counts), b=frequencies, axis=1) - log(dialogues))
        index = int(logs.argmin())
        return float(logs[index]), float(GRID[index])

    limit = -log(40 * family)
    for _ in range(36):
        midpoint = (low + high) / 2
        if optimize(midpoint)[0] < limit:
            high = midpoint
        else:
            low = midpoint
    endpoint = Decimal(ceil(high * 100000)) / 1000
    for _ in range(3):
        if endpoint >= support:
            return support
        _, slope = optimize(float(endpoint) / 100)
        if certifies_upper(differences, denominators, Decimal.from_float(slope), endpoint, family):
            return endpoint
        endpoint += Decimal(".001")
    return support


@lru_cache(maxsize=512)
def intervals(clusters, family):
    differences, denominators = zip(*clusters, strict=True)
    return -upper(tuple(-value for value in differences), denominators, family), upper(differences, denominators, family)


def scores_for(frame, contrast, arm, channel, metric):
    budget, name = contrast["budget"], contrast[arm]
    if budget == "between_budgets":
        name, budget = name.split("/", 1)
    return frame["budgets"][budget][name][channel][metric]


def compute(rows, contrast):
    channel = CHANNELS.index(contrast["channel"])
    metric = METRICS.index(contrast["metric"])
    clusters = defaultdict(lambda: [Decimal(0), 0])
    candidate, control = [], []
    for row in rows:
        if contrast["group"] not in row["groups"]:
            continue
        a, b = (scores_for(row, contrast, arm, channel, metric) for arm in ("method", "baseline"))
        candidate.append(a)
        control.append(b)
        owner = clusters[row["cluster"]]
        owner[0] += Decimal.from_float(float(a)) - Decimal.from_float(float(b))
        owner[1] += row["links"] if metric else 1
    total = sum(n for _, n in clusters.values())
    family = int(contrast["adjusted_family"])
    equal = all(abs(a - b) <= 1e-12 for a, b in zip(candidate, control, strict=True))
    lo, hi = (0, 0) if equal else intervals(tuple(sorted(map(tuple, clusters.values()))), family)
    verdict = "tie" if equal else "win" if lo > 0 else "loss" if hi < 0 else "unresolved"
    return dict(frames=len(candidate), dialogues=len(clusters), denominator=total,
                method_pct=100 * sum(candidate) / total, baseline_pct=100 * sum(control) / total,
                delta_pp=100 * float(sum(d for d, _ in clusters.values())) / total,
                lower_pp=str(lo), upper_pp=str(hi), verdict=verdict)


def verify_table(data, stored, output, split_column):
    with stored.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            measured = compute(data[row[split_column]], row)
            for key, value in measured.items():
                reference = row[key]
                matched = (reference == value if key == "verdict"
                           else isclose(float(value), float(reference), abs_tol=3e-10, rel_tol=0.0))
                if not matched:
                    raise ValueError(f"DMR contrast mismatch in {key}: {value} vs {reference}, {row}")
            writer.writerow(row | measured)
    return len(rows)
