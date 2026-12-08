"""A matched one-read policy and decoder ablations for native DMR references."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import xlogy
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_dmr_native as task


NOISE = .25
SOURCE_MARGIN = .25
STATE_GAIN = .02
ROUTE_SUPPORT = .30
UNKNOWN = '<other>'
LIMIT = 48
SEED = 737
SELECTORS = ('terminal', 'ec2', 'mutual_information', 'recent')
DECODERS = ('candidate', 'rules_off_independent', 'rules_off_closed',
            'rules_on_independent', 'locked_plan', 'same_start_inform_refer', 'independent_marginals')


def logit(rows, labels, weights):
    vectorizer = DictVectorizer()
    model = LogisticRegression(C=4., solver='liblinear', max_iter=500, random_state=SEED)
    model.fit(vectorizer.fit_transform(rows), labels, sample_weight=weights)
    return vectorizer, model


def field_features(query, field, embedding, near):
    age = query.turn-field.turn
    return {'kind': field.kind, 'role': field.role, 'query_role': query.role,
            'kind_and_role': f'{field.kind} {query.role}', 'speaker': field.speaker,
            'age': log(1+age), 'inverse_age': 1/age, 'latest': field.turn == near,
            'matching_role': query.role == field.role, 'semantic': float(embedding),
            'within_conjunction': query.size > 1, 'member_index': query.index}


def features(case, embeddings):
    current = embeddings[case.text, '']
    near = max(f.turn for f in case.fields)
    sims = np.asarray([embeddings[f.description, ''] for f in case.fields]) @ current
    return [field_features(q, f, s, near) for q in case.queries for f, s in zip(case.fields, sims, strict=True)]


def rules(case):
    text = task.words(case.text).split()
    vote = np.zeros(len(case.fields))
    for i, field in enumerate(case.fields):
        tokens = task.TOKEN.findall(field.kind.casefold())
        if any(t in text for t in tokens if len(t) > 3):
            vote[i] += log(2.)
    if any(w in text for w in ('last', 'latest', 'previous')):
        turn = max(f.turn for f in case.fields)
        vote += np.asarray([f.turn == turn for f in case.fields])*log(2.)
    return vote


def source_prior(case, embeddings, head, public_rules):
    vectorizer, estimator = head
    scores = estimator.decision_function(vectorizer.transform(features(case, embeddings)))
    scores = scores.reshape(len(case.queries), len(case.fields))
    if public_rules:
        scores += rules(case)
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    return p/p.sum(axis=1, keepdims=True)


def gate_row(prior, field, value, text, start, age):
    return {'source_score': float(prior[field]), 'start_score': float(prior[start]),
            'public_rank': int((prior > prior[field]).sum())/len(prior),
            'read_matches_mentions': task.contains(text, value), 'read_is_start': field == start,
            'age': log(1+age)}


@dataclass
class Models:
    source: tuple
    gate: tuple
    lexical: dict
    mention_boost: float
    training_frames: int
    training_links: int


def fit(training, embeddings):
    examples = list(task.examples(training))
    rows, targets, weights = [], [], []
    endorsements = Counter()
    for case, values, gold in examples:
        rows.extend(features(case, embeddings))
        text = task.words(case.text)
        mentioned = [task.contains(text, v) for v in values]
        for correct in gold:
            for i, yes in enumerate(mentioned):
                label = int(i == correct)
                targets.append(label)
                weight = 1. if label else 1./(len(values)-1)
                weights.append(weight)
                endorsements[label, yes] += weight
    source = logit(rows, targets, weights)
    del rows, targets, weights
    rows, targets, weights = [], [], []
    for case, values, gold in examples:
        text = task.words(case.text)
        priors = source_prior(case, embeddings, source, True)
        for prior, correct in zip(priors, gold, strict=True):
            start = int(prior.argmax())
            for i, field in enumerate(case.fields):
                rows.append(gate_row(prior, i, values[i], text, start, case.turn-field.turn))
                targets.append(int(i == correct))
                weights.append(1.)
    gate = logit(rows, targets, weights)
    priors = defaultdict(Counter)
    for dialogue in training:
        for turn in dialogue['turns']:
            for _, kind, _, value in task.graph_fields(turn.get('annotation')):
                priors[kind][value] += 1
    lexical = {}
    for kind, counts in priors.items():
        top = counts.most_common(LIMIT)
        other = counts.total()-sum(n for _, n in top)
        lexical[kind] = (*top, (UNKNOWN, max(1, other)))
    odds = (1+endorsements[1, True])*(1+endorsements[0, False])
    odds /= (1+endorsements[0, True])*(1+endorsements[1, False])
    return Models(source, gate, lexical, float(np.clip(odds, 1., 20.)), len(examples), sum(y for y in targets))


class Context:
    """The public context. Factual field values never enter it."""

    def __init__(self, case, embeddings, model):
        self.case = case
        self.text = task.words(case.text)
        self.model = model
        self.prior = {b: source_prior(case, embeddings, model.source, b) for b in (False, True)}
        kinds = sorted({f.kind for f in case.fields})
        lex = {k: model.lexical.get(k, ((UNKNOWN, 1),)) for k in kinds}
        self.values = tuple((k, v) for k in kinds for v, _ in lex[k])
        self.value_index = {x: i for i, x in enumerate(self.values)}
        self.support = {k: np.asarray([self.value_index[k, v] for v, _ in lex[k]]) for k in kinds}
        self.background = np.zeros((len(case.fields), len(self.values)))
        self.conditional = np.zeros_like(self.background)
        for i, field in enumerate(case.fields):
            ids = self.support[field.kind]
            weights = np.asarray([q for _, q in lex[field.kind]], dtype=float)
            self.background[i, ids] = weights/weights.sum()
            factors = [model.mention_boost if task.contains(self.text, v) else 1. for v, _ in lex[field.kind]]
            weights *= factors
            self.conditional[i, ids] = weights/weights.sum()
        self.groups = tuple(q.group if q.size > 1 else -1 for q in case.queries)
        self.fallback = max(range(len(case.fields)), key=lambda i: (self.prior[True][:, i].max(), case.fields[i].turn, i))
        self.start = {b: closed_decode(self.prior[b][:, :, None]*self.conditional[None, :, :], self.groups)
                      for b in (False, True)}

    def channels(self, q):
        support = self.support[self.case.fields[q].kind]
        channel = np.full((len(support), len(self.values)), NOISE/len(support))
        channel[np.arange(len(support)), support] += 1.-NOISE
        return support, channel

    def select(self):
        prior = self.prior[True]
        marginal = prior @ self.conditional
        ready = np.flatnonzero(prior.max(axis=0) >= ROUTE_SUPPORT)
        if self.fallback not in ready:
            ready = np.asarray([self.fallback])
        scores = {m: [] for m in SELECTORS}
        for q in ready:
            support, channel = self.channels(q)
            other = NOISE/len(support) + (1.-NOISE)*self.background[q, support]
            bound = prior[:, q, None]*self.conditional[q]
            joint = np.maximum(0., marginal-bound)[:, None, :]*other[None, :, None] + bound[:, None, :]*channel
            read_mass = joint.sum(axis=2)
            if not np.allclose(joint.sum(axis=(1, 2)), 1.):
                raise ValueError('A one-read model lost probability mass')
            terminal = joint.max(axis=2).sum(axis=1).mean()
            mi = (xlogy(joint, joint).sum(axis=(1, 2))-xlogy(read_mass, read_mass).sum(axis=1)
                  -xlogy(marginal, marginal).sum(axis=1)).mean()
            remaining = .5*np.mean(np.sum(read_mass*(read_mass**2 - np.sum(joint**2, axis=2)), axis=1))
            for method, score in zip(SELECTORS, (terminal, -remaining, mi, self.case.fields[q].turn), strict=True):
                scores[method].append((float(score), self.case.fields[q].turn, int(q)))
        return {method: max(row)[-1] for method, row in scores.items()}

    def posterior(self, paid, response, use_rules):
        kind = self.case.fields[paid].kind
        idx = self.value_index.get((kind, response), self.value_index[kind, UNKNOWN])
        probability = self.prior[use_rules][:, :, None]*self.conditional[None, :, :]
        alpha = NOISE/len(self.support[kind])
        weight_other = alpha+(1.-NOISE)*self.background[paid, idx]
        probability *= weight_other
        likelihood = np.full(len(self.values), alpha)
        likelihood[idx] += 1.-NOISE
        probability[:, paid, :] = self.prior[use_rules][:, paid, None]*self.conditional[paid]*likelihood
        return probability/probability.sum(axis=(1, 2), keepdims=True)

    def materialize(self, plan, paid, response):
        result = []
        for a, v in plan:
            kind, value = self.values[v]
            if a == paid and value == UNKNOWN and (kind, response) not in self.value_index:
                value = response
            result.append((a, kind, value))
        return tuple(result)


def independent(scores):
    return tuple(tuple(map(int, np.unravel_index(row.argmax(), row.shape))) for row in scores)


def closed_decode(scores, groups):
    if len(groups) == 1:
        return independent(scores)
    options = []
    for row in scores:
        a, v = row.nonzero()
        options.append(sorted(((log(float(row[i, j])), int(i), int(j)) for i, j in zip(a, v, strict=True)),
                              key=lambda entry: (-entry[0], entry[1], entry[2])))
    suffix = np.cumsum([max(row)[0] for row in reversed(options)])[::-1].tolist()+[0.]
    best, plan = -np.inf, ()
    used, values, chosen = set(), {}, []

    def visit(i, score):
        nonlocal best, plan
        if i == len(options):
            if score > best:
                best, plan = score, tuple(chosen)
            return
        group = groups[i]
        for delta, address, value in options[i]:
            if score+delta+suffix[i+1] <= best:
                break
            if (group >= 0 and (group, address) in used) or values.get(address, value) != value:
                continue
            fresh = address not in values
            values[address] = value
            if group >= 0:
                used.add((group, address))
            chosen.append((address, value))
            visit(i+1, score+delta)
            chosen.pop()
            if group >= 0:
                used.remove((group, address))
            if fresh:
                del values[address]

    visit(0, 0.)
    if not plan:
        raise ValueError('The public conjunction has no feasible source assignment')
    return plan


def decode(ctx, q, response, selector_only=False):
    def branches(use_rules, with_independent):
        posterior = ctx.posterior(q, response, use_rules)
        start = ctx.start[use_rules]
        lock = tuple((a, int(row[a].argmax())) for row, (a, _) in zip(posterior, start, strict=True))
        allowed = posterior.copy()
        for i, (a, v) in enumerate(lock):
            source_prob = posterior[i].sum(axis=1)
            gains = posterior[i].max(axis=1) - posterior[i, a, v]
            blocked = (source_prob-source_prob[a] <= SOURCE_MARGIN) | (gains <= STATE_GAIN)
            blocked[a] = False
            allowed[i, blocked] = 0.
        combined = closed_decode(allowed, ctx.groups)
        return combined, independent(allowed) if with_independent else None, lock, posterior

    close, separate, lock, law = branches(True, not selector_only)
    if selector_only:
        return {'candidate': ctx.materialize(close, q, response)}
    plain, plain_independent, _, _ = branches(False, True)
    starts = [a for a, _ in lock]
    vectorizer, model = ctx.model.gate
    age = ctx.case.turn - ctx.case.fields[q].turn
    x = [gate_row(row, q, response, ctx.text, a, age) for row, a in zip(ctx.prior[True], starts, strict=True)]
    probabilities = model.predict_proba(vectorizer.transform(x))[:, 1]
    inform = tuple((q, int(row[q].argmax())) if p > .5 else start
                   for row, p, start in zip(law, probabilities, lock, strict=True))
    marginal = tuple((int(row.sum(axis=1).argmax()), int(row.sum(axis=0).argmax())) for row in law)
    plans = (close, plain_independent, plain, separate, lock, inform, marginal)
    return {name: ctx.materialize(plan, q, response) for name, plan in zip(DECODERS, plans, strict=True)}


def valid(plan, groups):
    assignments, used = {}, set()
    for (address, kind, value), group in zip(plan, groups, strict=True):
        if assignments.get(address, (kind, value)) != (kind, value) or (group >= 0 and (group, address) in used):
            return False
        assignments[address] = kind, value
        used.add((group, address))
    return True
