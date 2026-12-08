"""Check the original SGD roster using only service and legal call identities."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

from experiments.io import atomic_json, sha
from . import edit_closure_noisy_dialogue as noisy
from .edit_closure_dialogue import read_split


def addresses(dialogues):
    roster = {}
    for d in dialogues:
        latest = {}
        for t, turn in enumerate(d.turns):
            latest.update((i, t) for i, s in enumerate(d.slots) if s in turn.earlier_call)
            if len(latest) >= 2:
                key = (d.cluster, d.service, t)
                if key in roster:
                    raise ValueError(f'Duplicate eligible frame {key}')
                roster[key] = [[i, stamp] for i, stamp in sorted(latest.items())]
    return roster


def run(paths):
    archived = json.loads(paths.archive.read_bytes())
    first, second, third = (json.loads(x.read_bytes())['roster'] for x in paths.screen)
    train, dev, official, reserve = [read_split(paths.data / name, multi=multi)
                                     for name, multi in (('train', False), ('dev', False), ('test', True), ('train', True))]
    if [x[2] for x in (train, dev, official, reserve)] != archived['datasets']:
        raise ValueError('The official or reserved SGD split changed')
    excluded = set(sorted({d.cluster for d in reserve[0]},
                          key=lambda k: (noisy.hash_rng('audit-dialogues', 8392, k).random(), k))[:2400])
    prior = [*train[0], *dev[0], *official[0], *(d for d in reserve[0] if d.cluster in excluded)]
    used = {d.cluster for d in prior}
    seen = {noisy.fingerprint(d) for d in prior}
    allowed = [d for d in reserve[0] if d.cluster not in used and noisy.fingerprint(d) not in seen]
    groups = {'official': official[0], 'unused_multi_service': allowed}
    result = {}
    for name, raw in groups.items():
        expected = addresses(raw)
        historical = {(r['dialogue'], r['service'], r['turn']): r['history'] for r in archived['records'][name]}
        if len(historical) != len(archived['records'][name]) or any(expected.get(k) != v for k, v in historical.items()):
            raise ValueError(f'Historic cohort contains unexpected frame addresses: {name}')
        by_dialogue = defaultdict(set)
        for dialogue, service, t in expected:
            by_dialogue[dialogue].add((dialogue, service, t))
        appeared = {k[0] for k in historical}
        screened = [set(r[name]) for r in (first, second, third)]
        if any(not s <= appeared for s in screened) or sum(map(len, screened)) != len(set.union(*screened)):
            raise ValueError('Screened rosters unexpectedly overlap or changed')
        result[name] = {'eligible_frames': len(expected), 'eligible_dialogues': len(by_dialogue),
                        'historically_scored_frames': len(historical), 'prior_screen_dialogues': len(set.union(*screened)),
                        'dialogues_only_omitted_from_small_screens': sorted(appeared - set.union(*screened)),
                        'never_scored_frames': sorted(expected.keys() - historical.keys()),
                        'never_scored_dialogues': sorted(by_dialogue.keys() - appeared)}
        print(name, 'eligible', len(expected), len(by_dialogue), 'scored', len(historical),
              'unused by all earlier scoring', len(result[name]['never_scored_frames']),
              'omitted from small screens', len(result[name]['dialogues_only_omitted_from_small_screens']), flush=True)
    atomic_json(paths.output, {'source': sha(__file__), 'archive': sha(paths.archive), 'screens': [sha(p) for p in paths.screen], 'cohorts': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'archive', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--screen', nargs=3, type=Path, required=True)
    run(cli.parse_args())
