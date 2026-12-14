"""Exact finite-sample upper bounds for paired superiority with the fixed decoder."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import joblib

from experiments.io import atomic_json, sha


BASELINES = ('frozen', 'mi', 'ec2', 'analytic', 'replan')


def exact_reward(receipt, alphabet):
    clean = int(receipt['clean']['correct'])
    noisy = (receipt['exact'] - .75*clean)*4*alphabet
    successes = round(noisy)
    if not 0 <= successes <= alphabet or abs(successes-noisy) > 1e-8:
        raise ValueError('The measured return does not integrate the declared discrete noise alphabet')
    return Fraction(3*clean, 4) + Fraction(successes, 4*alphabet)


def cohort_bound(rows, size, baseline, family):
    counts = defaultdict(Fraction)
    improvements = 0
    for row in rows:
        exact = [exact_reward(read,size[read['clean']['field'][0]]) for read in row['reads']]
        advantage = max(exact)-exact[row['pick'][baseline]]
        counts[row['dialogue']] += advantage
        improvements += advantage > 0
    n = len(counts)
    k = sum(v > 0 for v in counts.values())
    at_zero = Fraction(n-k,n)**n
    return {'frames':len(rows), 'dialogues':n, 'improvable_frames':improvements, 'improvable_dialogues':k,
            'oracle_point_advantage':float(sum(counts.values())/len(rows)), 'bootstrap_mass_at_zero':float(at_zero),
            'zero_lower_unadjusted':at_zero >= Fraction(1,40),
            'zero_lower_adjusted':at_zero >= Fraction(1,40*family)}


def audit(path, parser, output):
    recorded = json.loads(path.read_bytes())
    sizes = tuple(len(v) for v in joblib.load(parser)['routes']['vocab'])
    # Scope: three separate corpora and five pre-existing query policies.
    family = len(recorded['records'])*len(BASELINES)
    checked = {cohort:{m:cohort_bound(rows,sizes,m,family) for m in BASELINES}
               for cohort,rows in recorded['records'].items()}
    atomic_json(output, {'round_trip_rewards':'exact rational', 'family':family,'bounds':checked,
                         'record_sha':sha(path),'alphabet_sizes':sizes})
    for name, result in checked.items():
        print(name, {m:(r['improvable_dialogues'], r['oracle_point_advantage'], r['bootstrap_mass_at_zero'],
                       r['zero_lower_adjusted']) for m,r in result.items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('record', 'parser', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    audit(args.record,args.parser,args.output)
