"""Compile the frozen SGD request decoder and its certified address switch."""

from pathlib import Path

from benchmarks.replays import replay_source
from experiments.io import sha
from . import edit_closure_sgd_quantity_scope as scope
from . import edit_closure_sgd_request_act as request_act
from . import edit_closure_sgd_unread_provenance as provenance
from . import edit_closure_sgd_witness_route as witness_route
from .edit_closure_holdout_intake import read


MODE = 'request_witness'
SCOPED_REFERENCE = 'previous_scoped_quantity'
ROUTE_REFERENCE = 'request_decoder_previous_route'
CONTROLS = (SCOPED_REFERENCE, ROUTE_REFERENCE)
RESULTS = Path(__file__).resolve().parent/'results'
STAGES = {
    'provenance': ('edit_closure_sgd_unread_provenance_20261127', 'run-confirmed', provenance),
    'request_act': ('edit_closure_sgd_request_act_20261127', 'run', request_act),
    'route': ('edit_closure_sgd_witness_route_20261127', 'final', witness_route),
}


def identities(quantity):
    files = {name: RESULTS/root/split/'freeze.json' for name, (root, split, _) in STAGES.items()}
    locks = {name: read(file) for name, file in files.items()}
    receipts = {name: sha(file) for name, file in files.items()}
    names = {'provenance': 'parent_freeze', 'request_act': 'parent', 'route': 'before'}
    parents = {'provenance': quantity['freeze'], 'request_act': receipts['provenance'],
               'route': receipts['request_act']}
    selected = {}
    for name, lock in locks.items():
        module = STAGES[name][2]
        selection = lock['picked' if name == 'route' else 'selected']
        if (lock['source'] != sha(replay_source(files[name].parents[1]/'replay.py'))
                or lock['policy' if name == 'route' else 'rule'] != sha(module.__file__)
                or lock[names[name]] != parents[name] or lock['read_budget'] != 1
                or selection not in module.MODES or selection not in lock['admitted']):
            raise ValueError(f'The frozen SGD request-witness stage changed: {name}')
        selected[name] = selection
    if (locks['provenance']['route'] != quantity['route'] or locks['request_act']['route'] != quantity['route']
            or locks['route']['margin'] != quantity['margin']):
        raise ValueError('The SGD request-witness recipe changed its reference route or margin')
    return {'source': sha(__file__), 'freezes': receipts, 'selected': selected, 'margin': quantity['margin']}


def responses(dialogue, turn, history, states, baseline, scoped, protected, reference, recipe):
    """Preserve prior branch writes and select once from public response tables."""
    picked = recipe['selected']
    count_rules = provenance.proposals(dialogue, turn, history)[picked['provenance']]
    act_rules = request_act.proposals(dialogue, turn, history)[picked['request_act']]
    updated = []
    for q, (slot, _) in enumerate(history):
        before = baseline[q]
        counts = scope.responses(before, scoped[q], states, slot, protected, count_rules)
        updated.append(scope.responses(before, counts, states, slot, protected, act_rules))
    choices = witness_route.choose(updated, states, reference, witness_route.constraints(dialogue, turn), recipe['margin'])
    return choices[picked['route']], dict(enumerate(updated))
