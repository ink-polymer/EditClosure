"""Frozen English candidate with public one-read selection and closed post-read edits."""

from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np

from experiments.io import sha
from . import edit_closure_holdout_intake as intake
from . import edit_closure_relative_slot_fill as relative
from . import edit_closure_route_pair_binding as binding
from . import edit_closure_venue_scope as venue
from .edit_closure_entities import canonical
from .results.edit_closure_blind_intake_20261126 import english_pair_historical as selection
from .results.edit_closure_blind_intake_20261126 import english_read_stability as stability
from .results.edit_closure_public_plan_20261126 import replay as public


RESULTS = Path(__file__).resolve().parent/'results'/'edit_closure_blind_intake_20261126'
PACKAGE = RESULTS/'relative-slot'/'relative.joblib'
RECEIPT = RESULTS/'relative-slot'/'freeze.json'
ROUTE_PACKAGE = stability.replay.MODELS
ROUTE_RECEIPT = ROUTE_PACKAGE.parent/'run'/'freeze.json'


def identities(mpnet):
    frozen = intake.read(RECEIPT)
    if (frozen['model'] != sha(PACKAGE) or frozen['source'] != sha(relative.__file__)
            or frozen['reader'] != sha(relative.relations.__file__) or frozen['parent_reader'] != sha(venue.__file__)
            or (frozen['mpnet'], frozen['confidence'], frozen['read_budget'], frozen['noise'])
            != (mpnet, relative.MIN_CONFIDENCE, 1, .25)):
        raise ValueError('The frozen English venue and relative updates changed')
    route = intake.read(ROUTE_RECEIPT)
    if route['models'] != sha(ROUTE_PACKAGE) or route['read_budget'] != 1 or route['noise'] != .25:
        raise ValueError('The frozen English route package changed')
    return {'receipt': sha(RECEIPT), 'model': frozen['model'],
            'route_receipt': sha(ROUTE_RECEIPT), 'route_model': route['models'],
            'source': {Path(m.__file__).name: sha(m.__file__)
                       for m in (relative, relative.relations, venue, binding, public, public.lexical, public.policy,
                                 stability, stability.stability, stability.replay, selection, selection.combo,
                                 selection.combo.selector.fitted)},
            'entrypoint': sha(__file__)}


def load_route(paths):
    provenance, route = joblib.load(ROUTE_PACKAGE)
    if provenance != {key: sha(getattr(paths, key)) for key in public.ARTIFACTS}:
        raise ValueError('The route package uses different training evidence')
    return route


@dataclass(frozen=True)
class Candidate:
    relation_model: tuple
    vocabulary: tuple

    @classmethod
    def load(cls, models):
        identities(models.fitted[0]['weight_sha'])
        return cls(joblib.load(PACKAGE), venue.normalized_names(models.route[0]))

    @staticmethod
    def public_frame(frame):
        return public.public_frame(frame)

    @staticmethod
    def observed_frame(public_frame, paid, payload):
        return selection.REPLAY.add_label(public_frame, paid, payload)

    def prepare(self, frame, prefix, section, messages, seed, models):
        fields = frame.case.fields
        values = stability.frame_features(frame, prefix, section, messages,
                                          {'fields': [list(q) for q in fields], 'selected': {'frozen': seed}}, models)
        _, chosen = selection.public_choices(np.asarray(values['stability']), np.asarray(values['witnessed']), seed)
        extractor = models.route[0]
        lines = {t: canonical(text) for t, _, text in prefix}
        pair = binding.evidence(prefix, fields, lines, extractor)
        _, offers = binding.route.proven_venues(prefix, fields, lines, extractor) if pair else ({}, {})
        scope = venue.scopes(prefix, fields, venue.grounding.evidence(prefix, fields, extractor))
        predictions = relative.public_requests(prefix, extractor, self.relation_model)
        proposed = relative.relations.choices(predictions, prefix[-1][0], relative.MIN_CONFIDENCE, True)
        legacy = relative.relations.grounded_choices(prefix, extractor, proposed)[-1] if predictions else proposed
        return chosen, Updates(fields, prefix, lines, pair, offers, scope, predictions, legacy, self.vocabulary, models.catalog)


@dataclass(frozen=True)
class Updates:
    fields: tuple
    prefix: tuple
    lines: dict
    pair: object
    offers: dict
    scope: tuple
    predictions: dict
    legacy: tuple
    vocabulary: tuple
    catalog: dict

    def apply(self, event, response, plan):
        received = replace(event, response=response)
        if self.pair:
            proposal = binding.apply(received, plan, self.pair, self.lines, same_values=True, offers=self.offers)
            plan = selection.combo.preserve_sources(received, plan, proposal, self.fields)
        plan = venue.apply(received, plan, self.scope, self.vocabulary, self.catalog)
        return relative.apply(received, plan, self.prefix, self.fields, self.predictions, self.legacy, exact_witness=True)
