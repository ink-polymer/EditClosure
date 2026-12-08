"""Calibrate the additional evidence for a numeric request within a closed state law."""

from dataclasses import dataclass
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .edit_closure_dialogue import TOKEN


EPS = 1e-12
RIDGE = .01
REVISION = re.compile(r'\b(?:actually|instead|change|make that|rather)\b')
REQUEST = re.compile(r'\b(?:i (?:want|need|would like)|please|(?:can|could|would) you)\b')
CONTEXT = ('single_binding', 'bound_paid_slot', 'witnessed_response', 'responsibility',
           'revision', 'request', 'question', 'claims_already_decoded')


@dataclass(frozen=True)
class Evidence:
    mass: np.ndarray
    context: np.ndarray
    terms: tuple
    consistent: np.ndarray
    inconsistent: np.ndarray
    log_best_odds: np.ndarray


def extract(dialogue, turn, paid, menu, weight, original, bindings):
    if not bindings:
        return None
    slots, codes = zip(*bindings.items(), strict=True)
    matches = (menu.states[:, slots] == codes).all(axis=1)
    if not matches.any() or matches.all():
        return None
    mixture = weight[:, None]*menu.conditional + (1.-weight[:, None])*menu.prior
    probability = mixture[:, matches].sum(axis=1)
    a, b = (np.flatnonzero(mask) for mask in (matches, ~matches))
    yes = a[mixture[:, a].argmax(axis=1)]
    no = b[mixture[:, b].argmax(axis=1)]
    response = np.arange(len(mixture))
    log_best = np.log(mixture[response, yes].clip(1e-300)) - np.log(mixture[response, no].clip(1e-300))
    text = dialogue.turns[turn].user.casefold()
    context = np.column_stack((np.full(len(response), len(slots) == 1), np.full(len(response), paid in bindings),
        menu.witnessed, weight, np.full(len(response), bool(REVISION.search(text))),
        np.full(len(response), bool(REQUEST.search(text))), np.full(len(response), '?' in text), matches[original]))
    terms = tuple(sorted({token for i in slots for token in TOKEN.findall(dialogue.slots[i].casefold())}))
    return Evidence(probability, context, terms, yes, no, log_best)


def design(evidence, labels):
    text = np.broadcast_to([label in evidence.terms for label in labels], (len(evidence.mass), len(labels)))
    return np.column_stack((evidence.context, text))


def fit(offset, features, target, mass):
    initial = logit(offset.clip(EPS, 1.-EPS))
    x = np.column_stack((np.ones(len(features)), features))
    weight = mass / mass.sum()

    def objective(beta):
        score = initial + x @ beta
        loss = weight @ (np.logaddexp(0., score)-target*score)
        derivative = x.T @ (weight*(expit(score)-target))
        return float(loss+.5*RIDGE*(beta @ beta)), derivative+RIDGE*beta

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise ValueError(f'Numeric-request calibration failed: {result.message}')
    return result.x


def apply(evidence, original, increment):
    """Choose the MAP state after a common log-odds adjustment within the request event."""
    gain = evidence.log_best_odds + increment
    selected = np.where(gain > EPS, evidence.consistent, evidence.inconsistent)
    return np.where((np.abs(gain) <= EPS) | (np.abs(increment) <= EPS), original, selected)
