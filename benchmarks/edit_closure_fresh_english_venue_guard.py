"""Replay the guarded English decoder from training-only freezes."""

from inspect import getfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmarks.replays import replay_source
from experiments.io import sha

from . import edit_closure_accepted_offer_read as accepted
from . import edit_closure_attribute_reference as attribute
from . import edit_closure_confirmed_single_offer as single
from . import edit_closure_endpoint_alias as endpoint
from . import edit_closure_explicit_venue_offer as offer
from . import edit_closure_fresh_english_replay as original
from . import edit_closure_grounded_venue_names as grounded
from . import edit_closure_paid_route_joint as joint
from . import edit_closure_paid_venue_confirmation as paid
from . import edit_closure_paid_venue_read_guard as guard
from . import edit_closure_venue_alias_catalog as catalog


MODE = 'paid_venue_guard'
SINGLE_MODE = 'confirmed_single_offer'
ATTRIBUTE_MODE = 'scoped_attribute_reference'
JOINT_MODE = 'joint_paid_route'
OFFER_MODE = 'explicit_venue_offer'
RESPONSE_MODE = 'public_response_recovery'
OFFER_MODES = (OFFER_MODE, RESPONSE_MODE)
JOINT_MODES = (JOINT_MODE, *OFFER_MODES)
ATTRIBUTE_MODES = (ATTRIBUTE_MODE, *JOINT_MODES)
MODES = (MODE, SINGLE_MODE, *ATTRIBUTE_MODES)
RESULTS = Path(__file__).resolve().parent/'results'/'edit_closure_blind_intake_20261126'
STAGES = (('endpoint-alias', 'endpoint_alias_train_only', 'source', endpoint),
          ('grounded-venue', 'grounded_venue_training_freeze', 'implementation', grounded),
          ('paid-venue-confirmation', 'paid_venue_confirmation_train_audit', 'implementation', paid),
          ('paid-venue-read-guard', 'paid_venue_compatible_read_veto', 'implementation', guard))


def training_freezes():
    parent = original.identities('venue_relative')
    records, hashes = {}, {}
    expected = parent
    for name, stage, source_field, implementation in STAGES:
        path = RESULTS/name/'freeze.json'
        receipt = original.intake.read(path)
        if (receipt.get('stage') != stage or receipt.get(source_field) != sha(implementation.__file__)
                or receipt.get('parent') != expected or receipt.get('read_budget') != 1 or receipt.get('noise') != .25):
            raise ValueError(f'The English venue freeze changed: {name}')
        records[name] = receipt
        expected = hashes[name] = sha(path)
    return parent, records, hashes


def identities(mode=MODE):
    if mode not in MODES:
        raise ValueError(f'Unknown guarded English candidate: {mode}')
    parent, _, hashes = training_freezes()
    identity = {'mode': MODE, 'source': sha(__file__), 'venue_alias_catalog': sha(catalog.__file__),
                'training_freezes': hashes}
    identities = {**parent, MODE: identity}
    if mode != MODE:
        accepted_path = RESULTS/'accepted-offer'/'freeze.json'
        single_path = RESULTS/'confirmed-single-offer'/'freeze.json'
        acceptance = original.intake.read(accepted_path)
        confirmation = original.intake.read(single_path)
        training = confirmation['training']
        if (acceptance['stage'] != 'accepted_offer_training_audit' or acceptance['source'] != sha(accepted.__file__)
                or acceptance['parent'] != hashes['paid-venue-read-guard'] or acceptance['read_budget'] != 1
                or acceptance['noise'] != .25 or confirmation['stage'] != 'single_offer_training_audit'
                or confirmation['source'] != sha(single.__file__) or confirmation['parent'] != sha(accepted_path)
                or confirmation['read_budget'] != 1 or confirmation['noise'] != .25 or training['frames'] != 1834
                or not training['records'] or training['address_matches'] != len(training['records'])):
            raise ValueError('The confirmed English offer freeze changed')
        identities[SINGLE_MODE] = {'accepted_offer': sha(accepted_path), 'confirmations': sha(single_path),
                                   'training_release': confirmation['training_release'],
                                   'training_roster': confirmation['training_roster']}
    if mode in ATTRIBUTE_MODES:
        scope_path = RESULTS/'attribute-reference'/'freeze.json'
        scope = original.intake.read(scope_path)
        roles = list(attribute.training_roles(scope['training']['records']))
        if (scope['stage'] != 'attribute_reference_training_audit' or scope['source'] != sha(attribute.__file__)
                or scope['parent'] != identities[SINGLE_MODE]['confirmations'] or scope['read_budget'] != 1
                or scope['noise'] != .25 or scope['training']['frames'] != 1834 or not roles or roles != scope['roles']):
            raise ValueError('The scoped English reference freeze changed')
        identities[ATTRIBUTE_MODE] = {'freeze': sha(scope_path), 'roles': roles}
    if mode in JOINT_MODES:
        joint_path = RESULTS/'paid-route-joint'/'freeze.json'
        receipt = original.intake.read(joint_path)
        training = receipt['training_records']
        blocked = [list(q) for q in sorted({(r['read'][0], r['name']) for r in training if not r['supported']})]
        if (receipt['stage'] != 'paid_route_joint_training_audit' or receipt['source'] != sha(joint.__file__)
                or receipt['parent'] != identities[ATTRIBUTE_MODE]['freeze'] or receipt['read_budget'] != 1
                or receipt['noise'] != .25 or not training or receipt['blocked'] != blocked
                or any(receipt[k] != identities[SINGLE_MODE][k] for k in ('training_roster', 'training_release'))):
            raise ValueError('The joint paid route freeze changed')
        identities[JOINT_MODE] = {'freeze': sha(joint_path), 'blocked': blocked}
    if mode in OFFER_MODES:
        offer_path = RESULTS/'explicit-venue-offer'/'freeze.json'
        receipt = original.intake.read(offer_path)
        roles = list(offer.supported_roles(receipt['training_records']))
        if (receipt['stage'] != 'explicit_venue_offer_training_audit' or receipt['source'] != sha(offer.__file__)
                or receipt['driver'] != sha(replay_source(RESULTS/'english_explicit_offer_replay.py'))
                or receipt['parent'] != identities[JOINT_MODE]['freeze'] or receipt['read_budget'] != 1
                or receipt['noise'] != .25 or not roles or roles != receipt['roles']
                or any(receipt[k] != identities[SINGLE_MODE][k] for k in ('training_roster', 'training_release'))):
            raise ValueError('The explicit English venue offer freeze changed')
        identities[OFFER_MODE] = {'freeze': sha(offer_path), 'roles': roles}
    if mode == RESPONSE_MODE:
        from . import edit_closure_public_response_recovery as response
        from .replays.edit_closure_blind_intake_20261126 import english_public_response_replay as study

        response_path = RESULTS/'public-response-recovery-scoped'/'freeze.json'
        receipt = original.intake.read(response_path)
        roles = list(study.supported_roles(receipt['counts']))
        if (receipt['stage'] != 'public_response_training_audit' or receipt['source'] != sha(response.__file__)
                or receipt['driver'] != sha(study.__file__) or receipt['parent'] != identities[OFFER_MODE]['freeze']
                or receipt['read_budget'] != 1 or receipt['noise'] != .25 or roles != receipt['roles'] or not roles
                or any(receipt[k] != identities[SINGLE_MODE][k] for k in ('training_roster', 'training_release'))):
            raise ValueError('The public English response recovery freeze changed')
        identities[RESPONSE_MODE] = {'freeze': sha(response_path), 'roles': roles, 'closure': sha(response.plans.__file__),
                                     'scenario': sha(getfile(response.single_scenario)), 'route': sha(getfile(response.route_request))}
    return identities


def load_models(paths):
    from . import edit_closure_english_updates as base

    _, packages, _ = training_freezes()
    models = original.load_models(paths, 'venue_relative')
    training_archive = sha(paths.data/'train.json.zip')
    training_roster = sha(paths.reference)
    if any(p['training_archive'] != training_archive or p['training_roster'] != training_roster
           for p in (packages['endpoint-alias'], packages['grounded-venue'])):
        raise ValueError('The guarded English decoder requires the pinned training archive and roster')
    if packages['paid-venue-read-guard']['training_roster'] != training_roster:
        raise ValueError('The paid venue audit used a different training roster')
    aliases = {(r['slot'], r['surface'], r['qualifier']): r['rendered'] for r in packages['endpoint-alias']['catalog']}
    locators = {(r['role'], tuple(r['locator'])): next(iter(r['names']))
                for r in packages['grounded-venue']['training']['learned_locators'] if len(r['names']) == 1}
    vocabulary = models.route[0].venue_names
    first = endpoint.EndpointCandidate(base.Candidate.load(models), aliases)
    second = grounded.GroundedCandidate(first, grounded.Grounding.build(vocabulary, locators))
    return models, guard.Candidate.load(second, vocabulary)


def predict_release(args, frozen):
    mode = frozen.get('english_candidate')
    if mode not in MODES or frozen.get('english_prediction') != identities(mode):
        raise ValueError('English predictions require the sealed venue guard')
    manifest = original.intake.read(args.input)
    output = {}
    with TemporaryDirectory(prefix='editclosure-english-guarded-') as cache:
        paths = SimpleNamespace(data=args.crosswoz, past=args.multiwoz, features=args.features,
                                weights=args.weights, cache=Path(cache))
        models, guarded = load_models(paths)
        candidate = guarded
        if mode != MODE:
            identity = frozen['english_prediction'][SINGLE_MODE]
            if (identity['training_release'] != sha(paths.data/'train.json.zip')
                    or identity['training_roster'] != sha(paths.reference)):
                raise ValueError('The confirmed offer candidate needs its original training inputs')
            candidate = single.Candidate(accepted.Candidate(candidate))
        if mode in ATTRIBUTE_MODES:
            roles = tuple(frozen['english_prediction'][ATTRIBUTE_MODE]['roles'])
            candidate = attribute.Candidate(candidate, guarded.catalog, roles)
        if mode in JOINT_MODES:
            blocked = frozenset(map(tuple, frozen['english_prediction'][JOINT_MODE]['blocked']))
            candidate = joint.Candidate(candidate, blocked)
        if mode in OFFER_MODES:
            roles = frozenset(frozen['english_prediction'][OFFER_MODE]['roles'])
            candidate = offer.Candidate(candidate, guarded.catalog, roles)
        if mode == RESPONSE_MODE:
            from . import edit_closure_public_response_recovery as response

            roles = tuple(frozen['english_prediction'][RESPONSE_MODE]['roles'])
            candidate = response.Candidate(candidate, guarded.catalog, roles)
        for group in original.GROUPS:
            spec = manifest[group]
            source = original.intake.read_english(args.input.parent/spec['input'], spec.get('member'))
            output[group] = list(original.replay(source, group, frozen['intake']['groups'][group]['roster'],
                                                 paths, models, candidate=candidate))
            print(group, len(output[group]), 'frames with frozen predictions', flush=True)
    return output
