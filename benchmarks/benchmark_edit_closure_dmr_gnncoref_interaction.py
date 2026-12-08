"""Add a query–candidate interaction to the locked DMR GNNCoref head."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_dmr_gnncoref as base


FAMILY = base.FAMILY+2*2*len(base.BENCH.CHANNELS)*len(base.BENCH.METRICS)
METHODS = ('editclosure', 'gnncoref_interaction', 'gnncoref_linear')
CONTRASTS = {'editclosure_minus_interaction': {METHODS[0]: 1, METHODS[1]: -1},
             'interaction_minus_linear': {METHODS[1]: 1, METHODS[2]: -1}}


class InteractionHead(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        width = linear.in_features//2
        self.interaction = nn.Parameter(torch.zeros(width, width))

    def forward(self, pairs):
        query, candidate = pairs.chunk(2, dim=-1)
        score = ((query @ self.interaction)*candidate).sum(dim=-1, keepdim=True)
        return self.linear(pairs)+score


class GNNCorefInteraction(base.gnn.GNNCoref):
    def __init__(self, vocab, width):
        super().__init__(vocab, width)
        self.pair_classifier = InteractionHead(self.pair_classifier)


def combined_scores(args, lock, old):
    paired_path = args.output/'paired-scores.json'
    paired = base.BENCH.read(paired_path)
    if paired['lock'] != sha(lock):
        raise ValueError('The interacted predictions differ from the experiment freeze')
    report = {}
    with (patch.object(base.BENCH, 'FAMILY', FAMILY), patch.object(base.BENCH, 'METHODS', METHODS),
          patch.object(base.BENCH, 'CONTRASTS', CONTRASTS)):
        for name, rows in paired['panels'].items():
            both = []
            for a, b in zip(rows, old['panels'][name], strict=True):
                if any(a[k] != b[k] for k in ('key', 'links', 'reads', 'slices')) or a['scores']['candidate'] != b['scores']['candidate']:
                    raise ValueError('Original control and interaction must use the same frozen cases and addresses')
                both.append({**a, 'scores': dict(zip(METHODS, (a['scores']['candidate'], a['scores']['gnncoref'],
                                                              b['scores']['gnncoref']), strict=True))})
            report[name] = base.BENCH.paired(both)
    atomic_json(args.output/'comparisons.json', {'lock': sha(lock), 'paired': sha(paired_path), 'family': FAMILY,
                                               'draws': base.BENCH.DRAWS, 'panels': report}, replace=False)


def run(args):
    panels, original = base.setup(args)
    linear_lock = args.linear_archive/'lock.json'
    linear_pairs = args.linear_archive/'paired-scores.json'
    linear_scores = args.linear_archive/'scores.json'
    old, scores = map(base.BENCH.read, (linear_pairs, linear_scores))
    if (base.BENCH.read(linear_lock) != original or scores['lock'] != sha(linear_lock)
            or old['lock'] != scores['lock'] or scores['pairs'] != sha(linear_pairs)):
        raise ValueError('The original linear GNNCoref results or matched protocol changed')
    frozen = {**original, 'stage': 'locked_dmr_same_read_matching_gnncoref_interaction',
              'family': FAMILY, 'head': 'released additive head plus zero-initialized full bilinear interaction',
              'added_parameters': base.gnn.HIDDEN**2, 'interaction_runner': sha(__file__),
              'original_gnn_lock': sha(linear_lock), 'original_gnn_scores': sha(linear_scores),
              'original_gnn_pairs': sha(linear_pairs), 'contrasts': CONTRASTS}
    lock = args.output/'lock.json'
    with patch.object(base.gnn, 'GNNCoref', GNNCorefInteraction), patch.object(base, 'FAMILY', FAMILY):
        if args.phase == 'fit':
            args.output.mkdir(parents=True, exist_ok=True)
            atomic_json(lock, frozen, replace=False)
            base.fit(args, panels['dev'], lock)
            return
        if base.BENCH.read(lock) != frozen:
            raise ValueError('The interaction or its frozen protocol changed after training')
        base.score(args, panels, lock)
        combined_scores(args, lock, old)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('fit', 'score'))
    for name in ('train', 'dev', 'test', 'heads', 'fit', 'dev-cache', 'test-cache', 'weights',
                 'archive', 'linear-archive', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
