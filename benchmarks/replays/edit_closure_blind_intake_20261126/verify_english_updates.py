"""Exercise the new native English candidate on real archived regression cases."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_english_updates as updates
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_fresh_dialogue_scores as scoring
from benchmarks import edit_closure_fresh_english_replay as replay
from experiments.io import atomic_json, sha


HERE = artifact_path(__file__).parent
SAMPLES = {'ordinary': (('10223', 8), ('10505', 12), ('2051', 10), ('10446', 10)),
           'metadata': (('10223', 8), ('10505', 10), ('10919', 20), ('2365', 10))}


def public_mutation(frame, paid):
    reference = (frozenset({'fake terminal value'}),)*5
    hidden = {q: v if q == paid else 'fake unpaid name' for q, v in frame.case.hidden.items()}
    case = replace(frame.case, hidden=hidden, reference=reference, sources=(1, 2))
    turn = replace(frame.rank.turn, reference=reference, explicit=('fake explicit name',)*5)
    return replace(frame, rank=replace(frame.rank, case=case, turn=turn))


def run(paths):
    models = replay.load_models(paths, 'venue_relative')
    amendment = updates.Candidate.load(models)
    vocab = scoring.english_vocabulary()
    lock = gate.pinned_protocol('venue_relative')
    parser, _, _, frozen, reader = models.fitted[:5]
    original = replay.intake.read_english(paths.data/'val.json.zip', 'val.json')
    dev = replay.intake.read(HERE/'relative-slot'/'development.json')['groups']
    selections = replay.intake.read(HERE/'english-pair-copy-recovery.json')['groups']
    output = {}
    for _, section, raw, frames in replay.JOIN.old.partitions(paths, 'val', parser, frozen, reader['vectorizer']):
        native = {d['dialogue_id']: d for d in raw}
        if section == 'metadata':
            dense, _, _ = replay.trippy.encode(raw, paths.weights, paths.cache/'alias-dev', parser['weight_sha'])
        else:
            texts, digest = replay.trippy.text_bundle(raw)
            dense, _ = replay.trippy.cached(paths.features/'embeddings', 'val', texts, digest, parser['weight_sha'])
        embedding = {(d, t): value for (d, t, _, _), value in zip(replay.raw_text(raw), dense, strict=True)}
        known = {tuple(r['key']): r for r in dev[section]['records']}
        selected = {tuple(r['key']): r for r in selections[section]['records']}
        wanted = set(SAMPLES[section])
        by_key = {(f.case.dialogue.split(':', 1)[1], f.case.turn): f for f in frames}
        samples = list(by_key.values()) if paths.all else [f for k, f in by_key.items() if k in wanted]
        if not wanted <= by_key.keys() or (paths.all and len(samples) != len(known)):
            raise ValueError('The development regression cases changed')
        results, mutation_checked = [], False
        for frame in samples:
            d, t = frame.case.dialogue, frame.case.turn
            n = d.split(':', 1)[1]
            key = (d, t)
            observed = scoring.english_frames(original, {n: {t}})[n, None, t]
            prefix = replay.JOIN.visible_prefix(native[d], t)
            messages = original[n]['messages'][:t] if section == 'metadata' else ()
            art = embedding[key]
            new = replay.predict(frame, frame, prefix, art, section, messages, models, candidate=amendment)
            anticipated = known[key]['variants']['exact_witness']
            verifiable = {'candidate': anticipated['candidate'], 'fixed_plan': anticipated['controls']['fixed_plan'],
                          'trippy_mpnet': anticipated['controls']['trippy_mpnet'],
                          'shared_decoder_ec2': anticipated['controls']['ec2_shared'],
                          'shared_decoder_mi': anticipated['controls']['mi_shared']}
            choices = selected[key]['choices']
            legal = frame.case.fields
            by_arm = dict(zip((*replay.UPDATED_CONTROLS, 'candidate'),
                             (legal[choices[k]] for k in ('frozen', 'ec2', 'mi', 'guarded_copy')), strict=True))
            for method, address in by_arm.items():
                if new['arms'][method]['reads'] != [address]:
                    raise ValueError(f'The archived read decision did not reproduce: {key}/{method}')
            rule = lock['rules']['metadata_taxi' if section == 'metadata' else 'crosswoz_test']
            if (n, t) in wanted:
                old = replay.predict(frame, frame, prefix, art, section, messages, models)
                if new['arms']['original_frozen'] != old['arms']['candidate']:
                    raise ValueError(f'The original comparison trace changed: {key}')
                for method, arm in old['arms'].items():
                    if method != 'candidate' and method not in rule['same_address'] and new['arms'][method] != arm:
                        raise ValueError(f'An untouched original comparator changed: {key}/{method}')
            roster = [{'native_id': n, 'origin': ['development', n], 'frames': [
                {'turn': t, 'addresses': [list(q) for q in legal], 'copy_labels': sum(k >= 0 for k in observed.sources)}]}]
            _, scored = gate.pair_rows(section, roster, [json.loads(json.dumps(new))], rule, {(n, None, t): observed}, vocab)
            names = ['candidate', *rule['controls']]
            for method, target in verifiable.items():
                np.testing.assert_allclose(scored[0, names.index(method)], target, atol=1e-12, rtol=0., err_msg=f'{key}/{method}')
            if (n, t) in wanted and not mutation_checked:
                poisoned = public_mutation(frame, by_arm['candidate'])
                check = replay.predict(poisoned, poisoned, prefix, art, section, messages, models, candidate=amendment)
                if check['arms']['candidate'] != new['arms']['candidate']:
                    raise ValueError('Hidden terminal or unread values changed the candidate predictions')
                mutation_checked = True
            results.append({'key': key, 'reads': by_arm, 'arms': len(names),
                            'checked_against_development': list(verifiable), 'state_copy': scored[0, 0].tolist()})
            if len(results) % 50 == 0:
                print(section, len(results), '/', len(samples), flush=True)
        output[section] = results
        print(section, len(results), 'native development cases verified', flush=True)
    atomic_json(paths.output, {'stage': 'development_production_regression', 'source': sha(__file__),
                               'protocol': lock['english_prediction'], 'groups': output})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'features', 'cache', 'weights', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--all', action='store_true')
    run(cli.parse_args())
