"""Expose the training-selected alias-aware read choice in native replay."""

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.io import sha
from . import edit_closure_english_alias_support as policy
from . import edit_closure_english_output_support as support
from . import edit_closure_fresh_english_replay as original
from . import edit_closure_fresh_english_venue_guard as guard


MODE = 'alias_supported_read'
REFERENCE = 'read_before_alias_support'
TRAINING_MODE = 'protect_public_venues'
ROOT = guard.RESULTS


def identities():
    from .results.edit_closure_blind_intake_20261126 import english_alias_support_replay as study

    prior = guard.identities(guard.RESPONSE_MODE)
    package = ROOT/'english-alias-support'
    new_path, old_path = package/'freeze.json', ROOT/'english-read-certificate'/'freeze.json'
    result, parent = (original.intake.read(p) for p in (new_path, old_path))
    effects = result['training_effects'][TRAINING_MODE]
    checks = ('state_regressions', 'clean_regressions', 'copy_regressions',
              'uncovered_incumbent', 'uncovered_alternative', 'uncovered_gold')
    if (result['stage'] != 'english_alias_veto_training' or result['selected'] != TRAINING_MODE
            or result['read_budget'] != parent['read_budget'] or result['read_budget'] != 1
            or result['source'] != sha(study.__file__) or result['policy'] != sha(policy.__file__)
            or result['parent_freeze'] != sha(old_path) or result['training'] != sha(package/'training.json')
            or parent['source'] != sha(study.old.__file__) or parent['support'] != sha(support.__file__)
            or parent['policy'] != sha(study.old.certificate.__file__) or parent['mpnet'] != prior['mpnet']
            or result['mpnet'] != prior['mpnet'] or parent['parent'] != prior[guard.RESPONSE_MODE]['freeze']
            or effects['frames'] != 1834 or effects['state_gain_pp'] <= 0 or any(effects[k] for k in checks)):
        raise ValueError('The trained alias-aware read configuration changed')
    replay = study.replay
    inputs = (replay, replay.prior, replay.prior.replay, replay.confirmations, replay.PREV, replay.PREV.COMBO,
              replay.policy, study.old.certificate, support, support.grounding, support.routes, support.venues)
    return {**prior, MODE: {'source': sha(__file__), 'training': sha(new_path), 'policy': result['policy'],
                            'parent_selection': sha(old_path), 'reference': REFERENCE,
                            'simulation': {Path(m.__file__).name: sha(m.__file__) for m in inputs}}}


@dataclass(frozen=True)
class Candidate:
    parent: object
    catalog: tuple
    incumbents: dict = field(default_factory=dict)

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, payload):
        return self.parent.observed_frame(frame, paid, payload)

    def prepare(self, frame, prefix, section, messages, seed, models):
        from .results.edit_closure_blind_intake_20261126 import english_read_dominance_replay as replay

        incumbent, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        case = frame.case
        key = case.dialogue.split(':', 1)[1], None, case.turn
        fields = case.fields
        self.incumbents[key] = fields[incumbent]
        request = replay.current.recovery.route_request(prefix, messages, case.turn)
        allowed = support.allowed(prefix, fields, models.route[0], models.catalog, request)[support.MODES[-1]]
        if not allowed:
            return incumbent, edits
        proof = replay.confirmations.public_confirmations(prefix, fields, self.catalog)
        strong = {q: proof[a].name for q, a in enumerate(fields) if a in proof}
        proposed = replay.prior.proposals(prefix, fields, messages, models)
        names = {q: name or strong[q] for q, name in enumerate(proposed)
                 if (name is not None or q in strong) and (q not in strong or name in (None, strong[q]))}
        candidates = sorted(names.keys() - {incumbent})
        if not candidates:
            return incumbent, edits
        context = replay.PREV.COMBO.context(frame, prefix, section, models)
        if context[-1]['frozen'] != seed:
            raise ValueError('The alias-aware simulator changed the original features or acquisition seed')
        laws = {}
        for q in (incumbent, *candidates):
            address = fields[q]
            alphabet = case.priors[address][0]
            value = names.get(q, alphabet[0])
            hypothesis = replay.prior.replay.add_label(frame, address, value)
            simulated = replay.table(hypothesis, frame, prefix, section, messages, q, context, models, edits)
            laws[q] = replay.policy.Law.from_table(simulated, alphabet, value)
            if q == incumbent:
                clean = {laws[q].nominal} if q in names else set(simulated.values())
        before = laws[incumbent]
        bounds = {q: policy.certify(before, laws[q], clean, allowed) for q in candidates}
        target = max(bounds, key=bounds.get)
        if bounds[target] <= 0:
            return incumbent, edits
        after = laws[target]
        states = before.uniform_states.keys() | after.uniform_states.keys() | {after.nominal[0], *(v for v, _ in clean)}
        enlarged = policy.broaden(allowed, states, prefix, protect_public_venues=True)
        keep = policy.permits_switch(before, after, clean, allowed, enlarged, {after.nominal})
        return (target if keep else incumbent), edits


def replay_group(source, group, roster, paths, models, parent, catalog):
    candidate = Candidate(parent, catalog)
    rows = list(original.replay(source, group, roster, paths, models, candidate=candidate))
    switched = {row['key'] for row in rows if row['arms']['candidate']['reads'] != [candidate.incumbents[row['key']]]}
    affected = {key[0] for key in switched}
    changed = [r for r in roster if r['native_id'] in affected]
    reference_paths = SimpleNamespace(**{**vars(paths), 'cache': paths.cache/'reference'}) if len(changed) != len(roster) else paths
    references = {r['key']: r['arms']['candidate'] for r in original.replay(
        source, group, changed, reference_paths, models, candidate=parent) if r['key'] in switched} if switched else {}
    if references.keys() != switched:
        raise ValueError('The frozen prior reader did not cover each changed address')
    for row in rows:
        key = row['key']
        reference = references.get(key, row['arms']['candidate'])
        if reference['reads'] != [candidate.incumbents[key]]:
            raise ValueError('The frozen prior read was not reproduced')
        row['arms'][REFERENCE] = reference
    return rows


def predict_release(args, frozen):
    from .results.edit_closure_blind_intake_20261126 import english_read_dominance_replay as replay

    if frozen.get('english_candidate') != MODE or frozen.get('english_prediction') != identities():
        raise ValueError('Native alias-aware replay requires its frozen training configuration')
    manifest = original.intake.read(args.input)
    output = {}
    with TemporaryDirectory(prefix='editclosure-english-alias-read-') as cache:
        paths = SimpleNamespace(data=args.crosswoz, past=args.multiwoz, features=args.features,
                                weights=args.weights, cache=Path(cache))
        _, models, catalog, parent = replay.load(paths)
        for group in original.GROUPS:
            spec = manifest[group]
            source = original.intake.read_english(args.input.parent/spec['input'], spec.get('member'))
            roster = frozen['intake']['groups'][group]['roster']
            output[group] = replay_group(source, group, roster, paths, models, parent, catalog)
            print(group, len(output[group]), 'frames with alias-aware predictions', flush=True)
    return output
