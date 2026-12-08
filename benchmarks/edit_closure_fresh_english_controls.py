"""Original English one-read selectors and response tables, with read values resolved after selection."""

import numpy as np

from . import benchmark_edit_closure_complete as complete
from .benchmark_edit_closure_copy_rank import RATE, pick_query
from . import benchmark_edit_closure_read_value as value
from . import benchmark_edit_closure_robust_five_slot as robust
from . import benchmark_edit_closure_source_verifier as verifier
from . import edit_closure_copy_rank as rank
from .edit_closure_entities import canonical
from .edit_closure_open_replan import materialize


COMPLETE = ('complete_independent', 'complete_ec2', 'complete_mi', 'complete_previous',
            'complete_analytic', 'complete_same_read_fixed')
ROBUST = tuple(f'robust_{m}' for m in ('replan', *robust.BASELINES))


def classic_address(frame, decoder, parser, old):
    fields = frame.case.fields
    controls = complete.other_queries(frame.rank)
    if decoder['gate'] is None:
        params = (old['ranker'], old['blend'], parser['trust']) if old['forecast'] else ()
        matrix = [complete.query_features(frame.rank, q, *params) for q in fields]
        rule = old
    else:
        matrix = [verifier.acquisition_features(frame, q, parser, old, decoder['model'], decoder['gate']) for q in fields]
        rule = decoder
    return fields[pick_query(matrix, rule['utility'], fields.index(controls['ec2']), rule['margin'])]


def classic_table(frame, field, decoder, parser, old, *, local=False, fixed=False):
    case = frame.case
    read = rank.read_view(frame.rank, field, RATE, parser['trust'])
    vocabulary = {v for w in case.worlds for v in w.answer if isinstance(v, str)}
    before = case.worlds[frame.rank.start]
    protect = decoder.get('protect_route', False)
    literals = tuple(v for v in before.plan[3:] if isinstance(v, str) and v) if protect else ()
    user, system = (' '+canonical(text)+' ' for text in (frame.rank.turn.user, frame.rank.turn.system))
    classes = {}
    for response in dict.fromkeys((*read.names, case.hidden[field])):
        if decoder['gate'] is None:
            support = rank.witness_text(user, system, response)
            matches = tuple(response == name for name in before.answer) if local else ()
            key = (read.buckets.get(response, read.buckets[None]), response in frame.rank.allowed_names[field], support, matches)
            if key not in classes:
                classes[key] = rank.rank_after_read(frame.rank, read, response, old['ranker'], old['blend'], local=local,
                                                   evidence=support, fixed=fixed, source_penalty=decoder['source_penalty'])
        else:
            key = verifier.response_key(frame, read, response, vocabulary)
            if literals:
                key = (*key, *(verifier.names_compatible(v, response) for v in literals))
            if key not in classes:
                initial, options = verifier.candidates(frame, read, response, old, local=local, fixed=fixed)
                if protect:
                    options = [p for p in options if verifier.protects_literal(frame, field, response, p)]
                classes[key] = verifier.verified_choice(initial, options, decoder['model'], *decoder['gate'])
        world = case.worlds[classes[key]]
        yield response, materialize(world, field, response), world.plan


def classic_arms(frame, original, parser, old, prior, base, section, paid, base_inputs):
    decoder = base['configuration'][section]['decoder']
    fields = frame.case.fields
    proposals = complete.other_queries(frame.rank)
    anchors = {name: fields.index(proposals[name]) for name in ('ec2', 'mi', 'analytic')}
    local = {**anchors, 'analytic': fields.index(proposals['local_analytic'])}
    independent = fields[base['independent'].choose(base_inputs, local)]
    earlier = classic_address(original, prior, parser, old)
    for name, source, field, model in (
            ('independent', frame, independent, decoder), ('ec2', frame, proposals['ec2'], decoder),
            ('mi', frame, proposals['mi'], decoder), ('previous', original, earlier, prior),
            ('analytic', frame, proposals['analytic'], decoder), ('same_read_fixed', frame, paid, decoder)):
        yield f'complete_{name}', field, classic_table(source, field, model, parser, old, local=name == 'independent',
                                                     fixed=name == 'same_read_fixed')


def guarded_table(update, inputs, section, opened, guard):
    read, case = update.correction.read, update.frame.case
    categories = {}
    for response in read.names:
        categories.setdefault(update.response_class(response), []).append(response)
    clean = case.hidden[read.key]
    clean_class = update.response_class(clean)
    categories.setdefault(clean_class, [])
    outcomes, responses = [], []
    for key, values in categories.items():
        sample = values[0] if values else clean
        options = update.alternatives(sample)
        worlds = tuple(value.expanded.with_response(w, read.key, sample) for w in (options.base, *options.alternatives))
        outcomes.append(value.expanded.Outcome(0., np.empty(0), np.empty(0), options.features, read.key, None, worlds))
        responses.append(tuple(dict.fromkeys((*values, *((clean,) if key == clean_class else ())))))
    trial = value.expanded.Trial((case.dialogue, case.turn), section, (read.key,), {}, inputs[None, :], [outcomes], (), (), section)
    (issued,) = value.selective.envelope([trial], opened, opened['decoder'])
    family, penalty, threshold = guard['winner']['setting']
    predictions = (value.selective.gate_predictions([issued], guard['model'])[0][0]
                   if family != 'retain' and any(form is not None for form in issued[0]) else [None]*len(outcomes))
    for row, values, form, estimate in zip(outcomes, responses, issued[0], predictions, strict=True):
        chosen = form[0] if estimate is not None and estimate[0]-penalty*estimate[1] > threshold else 0
        world = row.worlds[chosen]
        for observed in values:
            yield observed, materialize(world, read.key, observed), world.plan


def robust_arms(frame, spans, hints, inputs, controls, section, config, fitted, lean, policy, *, matched=None):
    parser, old, _, _, _, _, correction, opened, guard, _ = fitted
    case = frame.case
    updates = [value.OpenUpdate(value.StateCorrection(frame, q, parser, old, config, value.SUPPORT, section == 'metadata'),
                                correction, spans, hints) for q in case.fields]
    extra = [value.public_simulation(u, case.priors[u.field], opened, guard, row)
             for u, row in zip(updates, inputs, strict=True)]
    placeholders = tuple({'exact': 0., 'source': 0.} for _ in case.fields)
    receipt = value.FieldReceipts((case.dialogue, case.turn), '', section, np.column_stack((inputs, extra)),
                                  controls, placeholders, 0, (), ())
    state = robust.to_state(receipt, lean)
    (forecast,) = robust.forecasts([state], policy['models'])
    indexes = {'replan': robust.selected(state, forecast, policy['winner']['setting']), **state.controls}
    if matched is not None:
        indexes['frozen'] = matched
    tables = {q: list(guarded_table(updates[q], inputs[q], section, opened, guard)) for q in set(indexes.values())}
    for name, q in indexes.items():
        yield f'robust_{name}', case.fields[q], tables[q]
