"""Evaluate exact public-law routing on the current frozen English decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_english_read_dominance as policy
from benchmarks import edit_closure_english_updates as ancestor
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_paid_venue_confirmation as confirmations
from benchmarks.edit_closure_open_replan import materialize, opening
from experiments.io import atomic_json, sha
from . import english_read_stability as prior
from . import english_read_stability_train as saved_training
from . import latest_one_read_ceiling as current


MODES = ('dual_speaker', 'augmented')
BASE = 'frozen'
CONTROLS = (BASE, *current.PREV.CONTROLS)
RUN, JOIN, PREV = current.RUN, current.JOIN, current.PREV
guard = current.guard
EPS = 1e-10
CACHED = artifact_path(__file__).with_name('english-read-stability-training.json')


@dataclass(frozen=True)
class CachedTraining(ancestor.Candidate):
    cached: dict
    checked: frozenset

    def prepare(self, frame, prefix, section, messages, seed, models):
        fields = frame.case.fields
        key = frame.case.dialogue, frame.case.turn
        row = self.cached[key]
        expected = {'fields': [list(a) for a in fields], 'selected': {'frozen': seed}}
        if section != 'ordinary' or row['fields'] != expected['fields'] or row['selected']['frozen'] != seed:
            raise ValueError(f'The cached public training read menu changed at {key}')
        stability = np.asarray(row['stability'])
        witnessed = np.asarray(row['witnessed'])
        if key in self.checked:
            fresh = prior.frame_features(frame, prefix, section, messages, expected, models)
            np.testing.assert_allclose(stability, fresh['stability'], atol=EPS, rtol=0.)
            np.testing.assert_array_equal(witnessed, fresh['witnessed'])
        _, chosen = ancestor.selection.public_choices(stability, witnessed, seed)
        extractor = models.route[0]
        lines = {t: ancestor.canonical(text) for t, _, text in prefix}
        pair = ancestor.binding.evidence(prefix, fields, lines, extractor)
        _, offers = ancestor.binding.route.proven_venues(prefix, fields, lines, extractor) if pair else ({}, {})
        scope = ancestor.venue.scopes(prefix, fields, ancestor.venue.grounding.evidence(prefix, fields, extractor))
        predictions = ancestor.relative.public_requests(prefix, extractor, self.relation_model)
        proposed = ancestor.relative.relations.choices(predictions, prefix[-1][0], ancestor.relative.MIN_CONFIDENCE, True)
        legacy = ancestor.relative.relations.grounded_choices(prefix, extractor, proposed)[-1] if predictions else proposed
        return chosen, ancestor.Updates(fields, prefix, lines, pair, offers, scope, predictions, legacy, self.vocabulary,
                                        models.catalog)


def training_cache(paths, models, frozen):
    doc = RUN.intake.read(CACHED)
    if (doc['stage'] != 'original_train_one_read_labels' or doc['source'] != sha(saved_training.__file__)
            or doc['stability_source'] != sha(prior.stability.__file__) or doc['decoder_source'] != sha(prior.replay.__file__)
            or doc['reference'] != sha(paths.reference) or doc['release'] != sha(paths.data/'train.json.zip')
            or doc['mpnet'] != models.fitted[0]['weight_sha'] or doc['read_budget'] != 1):
        raise ValueError('The public cached stability inputs changed')
    fields = ('fields', 'selected', 'stability', 'witnessed')
    rows = {tuple(r['key']): {name: r[name] for name in fields} for r in doc['rows']}
    if len(rows) != 1834 or len(doc['rows']) != len(rows):
        raise ValueError('Incomplete training stability cache')
    # Use the first frames with two nominations, and a deterministic sparse sample.
    eligible = (key for key, row in rows.items() if sum(row['witnessed']) >= 2)
    ordered = sorted(eligible, key=lambda key: sha256(repr(key).encode()).digest())
    middle = frozen.parent
    endpoint = middle.parent
    original = endpoint.parent
    cached = CachedTraining(original.relation_model, original.vocabulary, rows, frozenset(ordered[:12]))
    return replace(frozen, parent=replace(middle, parent=replace(endpoint, parent=cached)))


def load(paths, use_training_cache=False):
    ids = guard.identities(guard.RESPONSE_MODE)
    models, frozen = guard.load_models(paths)
    if use_training_cache:
        frozen = training_cache(paths, models, frozen)
    decoder = guard.single.Candidate(guard.accepted.Candidate(frozen))
    decoder = guard.attribute.Candidate(decoder, frozen.catalog, tuple(ids[guard.ATTRIBUTE_MODE]['roles']))
    decoder = guard.joint.Candidate(decoder, frozenset(map(tuple, ids[guard.JOINT_MODE]['blocked'])))
    decoder = guard.offer.Candidate(decoder, frozen.catalog, frozenset(ids[guard.OFFER_MODE]['roles']))
    return ids, models, frozen.catalog, current.recovery.Candidate(decoder, frozen.catalog,
                                                                    tuple(ids[guard.RESPONSE_MODE]['roles']))


def table(observation, public, prefix, section, messages, q, context, models, edits):
    _, branches = PREV.read_scenarios(observation, public, prefix, section, messages, q, context, models)
    predicted = {}
    field = public.case.fields[q]
    for event, variants in branches:
        for reply in RUN.response_values(event):
            plan = edits.apply(event, reply, variants['candidate'])
            if reply in predicted or event.field != field or opening(plan.world) not in (None, field):
                raise ValueError('Public simulation did not preserve the legal read')
            shown = plan.render(materialize(plan.world, field, reply))
            signature = tuple(JOIN.signature(a) for a in plan.world.plan[3:])
            predicted[reply] = shown, signature
    return predicted


def points(predicted, case, address):
    factual = case.hidden[address]
    alphabet = case.priors[address][0]
    if set(predicted) != set(alphabet) | {factual}:
        raise ValueError('The factual table omitted a possible response')

    def score(reply):
        displayed, signature = predicted[reply]
        return (
            int(all(value in target for value, target in zip(displayed, case.reference, strict=True))),
            sum(s >= 0 and s == found for s, found in zip(case.sources, signature, strict=True)),
        )

    clean = score(factual)
    noisy = .75*np.asarray(clean)+.25*np.mean([score(v) for v in alphabet], axis=0)
    return clean, noisy.tolist()


def inspect(frame, prefix, section, messages, models, decoder, catalog, saved):
    case = frame.case
    key = case.dialogue, case.turn
    fields = case.fields
    # Only public context enters either nomination list.
    proof = confirmations.public_confirmations(prefix, fields, catalog)
    strong = {q: proof[a].name for q, a in enumerate(fields) if a in proof}
    named = prior.proposals(prefix, fields, messages, models)
    wide = {q: name or strong[q] for q, name in enumerate(named) if (name is not None or q in strong)
            and (q not in strong or name in (None, strong[q]))}
    proposals = dict(zip(MODES, (strong, wide), strict=True))
    counts = {m: len(items) for m, items in proposals.items()}
    result = {'key': key, 'endpoints': sum(s >= 0 for s in case.sources), 'nominations': counts,
              'switched': dict.fromkeys(MODES, False), 'public_eligible': dict.fromkeys(MODES, False)}
    if all(n < 2 for n in counts.values()):
        return result
    public = decoder.public_frame(frame)
    context = PREV.COMBO.context(public, prefix, section, models)
    seed = context[-1]['frozen']
    result['original_seed'] = fields[seed]
    incumbent, edits = decoder.prepare(public, prefix, section, messages, seed, models)
    if saved is not None and tuple(saved['read']) != fields[incumbent]:
        raise ValueError(f'The public nominator changed the frozen read at {key}')
    choices, simulations = {}, {}
    for mode, names in proposals.items():
        if len(names) < 2 or incumbent not in names:
            continue
        result['public_eligible'][mode] = True
        laws = {}
        for q, name in names.items():
            label = prior.replay.add_label(public, fields[q], name)
            args = prefix, section, messages, q, context, models, edits
            simulation = simulations.get((q, name))
            if simulation is None:
                simulation = simulations[q, name] = table(label, public, *args)
            laws[q] = policy.Law.from_table(simulation, case.priors[fields[q]][0], name)
        choice = policy.choose(laws, incumbent)
        if choice != incumbent:
            choices[mode] = choice
    if not choices:
        return result

    # Neither the labels nor the actual read values enter the route decision above.
    final = {}
    for q in sorted({incumbent, *choices.values()}):
        address = fields[q]
        predicted = table(frame, public, prefix, section, messages, q, context, models, edits)
        for (at, _), simulated in simulations.items():
            if at == q and any(simulated[v] != predicted[v] for v in case.priors[address][0]):
                raise ValueError(f'The public simulation disagrees with the real decoder at {key}/{address}')
        clean, noisy = points(predicted, case, address)
        final[q] = {'read': address, 'clean': clean, 'noisy': noisy}
    if saved is not None:
        np.testing.assert_allclose(final[incumbent]['noisy'], saved['candidate'], atol=EPS, rtol=0.)
    result['fixed'] = final[incumbent]
    result['updates'] = {m: final[q] for m, q in choices.items()}
    result['switched'].update(dict.fromkeys(choices, True))
    result['actual_witnesses'] = {m: [proposals[m][q] == case.hidden[fields[q]] for q in (incumbent, choice)]
                                  for m, choice in choices.items()}
    return result


def partition(paths, split, models, decoder, catalog, development=None):
    release = RUN.intake.read_english(paths.data/f'{split}.json.zip', f'{split}.json')
    parser, _, _, selector, reader = models.fitted[:5]
    views = {}
    if split == 'train':
        locked = joblib.load(paths.reference)['rows']['train']
        pinned = {tuple(r['key']): r['fields'][r['controls']['frozen']] for r in locked}
        if len(pinned) != len(locked) or len(locked) != 1834:
            raise ValueError('The original training roster changed')
    for _, section, raw, frames in JOIN.old.partitions(paths, split, parser, selector, reader['vectorizer']):
        archive = {tuple(r['key']): r for r in development[section]['records']} if development is not None else None
        by_id = {d['dialogue_id']: d for d in raw}
        rows = []
        for frame in frames:
            key = d, t = frame.case.dialogue, frame.case.turn
            visible = JOIN.visible_prefix(by_id[d], t)
            messages = release[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            saved = archive.pop(key) if archive is not None else None
            row = inspect(frame, visible, section, messages, models, decoder, catalog, saved)
            if split == 'train':
                original = pinned.pop(key)
                if 'original_seed' in row and tuple(row['original_seed']) != tuple(original):
                    raise ValueError(f'The original training seed changed at {key}')
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(frames):
                print(split, section, len(rows), '/', len(frames), flush=True)
        if archive:
            raise ValueError('The development roster changed')
        views[section] = rows
    if split == 'train' and (pinned or set(views) != {'ordinary'}):
        raise ValueError('The locked training partition was incomplete')
    return views


def effects(rows, mode):
    mapped = [r for r in rows if r['switched'][mode]]
    delta = [np.asarray(r['updates'][mode]['noisy'])-r['fixed']['noisy'] for r in mapped]
    return {'frames': len(rows), 'public_eligible': sum(r['public_eligible'][mode] for r in rows), 'switches': len(mapped),
            'dialogues': len({r['key'][0] for r in mapped}),
            'state_gain_pp': 100*float(sum(d[0] for d in delta))/len(rows),
            'state_regressions': sum(bool(d[0] < -EPS) for d in delta),
            'copy_regressions': sum(bool(d[1] < -EPS) for d in delta),
            'clean_regressions': sum(any(a < b for a, b in zip(r['updates'][mode]['clean'], r['fixed']['clean'], strict=True))
                                      for r in mapped)}


def compare(rows, archive, family):
    known = {tuple(r['key']): r for r in archive}
    results = {}
    for mode in MODES:
        scores = []
        for r in rows:
            original = known[tuple(r['key'])]
            axes = [r.get('updates', {}).get(mode, {}).get('noisy', original['candidate']),
                    original['candidate'], *(original['controls'][m] for m in PREV.CONTROLS)]
            scores.append(axes)
        bands = gate.comparisons(rows, np.asarray(scores), {'metrics': ['state', 'copy_source'], 'controls': CONTROLS}, family)
        results[mode] = {'effects': effects(rows, mode), 'comparison': bands}
    return results


def run(paths):
    ids, models, catalog, decoder = load(paths)
    _, _, _, train_decoder = load(paths, use_training_cache=True)
    train = partition(paths, 'train', models, train_decoder, catalog)['ordinary']
    summary = {m: effects(train, m) for m in MODES}
    admissible = [m for m in MODES if summary[m]['state_gain_pp'] > EPS
                  and not any(summary[m][key] for key in ('clean_regressions', 'copy_regressions', 'state_regressions'))]
    chosen = max(admissible, key=lambda m: summary[m]['state_gain_pp'], default=BASE)
    print('training', chosen, summary, flush=True)
    paths.output.mkdir()
    raw = paths.output/'training.json'
    atomic_json(raw, {'records': train})
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'stage': 'english_public_dominance_training', 'source': sha(__file__),
                         'policy': sha(policy.__file__), 'parent': ids[guard.RESPONSE_MODE]['freeze'],
                         'read_budget': 1, 'training': sha(raw), 'public_cache': sha(CACHED),
                         'selected': chosen, 'effects': summary})
    archive = RUN.intake.read(current.ENGLISH)
    if archive['freeze'] != ids[guard.RESPONSE_MODE]['freeze']:
        raise ValueError('The archived English decoder changed')
    held = partition(paths, 'val', models, decoder, catalog, archive['groups'])
    family = archive['family'] + 2*len(MODES)*len(held)*len(CONTROLS)
    dev = {section: compare(rows, archive['groups'][section]['records'], family) for section, rows in held.items()}
    atomic_json(paths.output/'development.json', {'stage': 'english_public_read_archived_development',
                                                  'family': family, 'freeze': sha(freeze), 'archive': sha(current.ENGLISH),
                                                  'groups': dev, 'records': held})
    print({s: {m: opts['effects'] for m, opts in view.items()} for s, view in dev.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'features', 'weights', 'cache', 'past', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    run(parser.parse_args())
