"""Test whether changes in terminal slot provenance identify a missing Frames source."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_frames_plan_value as study
from . import benchmark_frames_shared_score_admission as admission

prev, engine = study.prev, study.engine
ROOT = admission.ROOT / 'terminal-donors'
ARMS = engine.ARMS
FAMILY = admission.FAMILY + 256


def active_donors(plan, q, response):
    donors = {}
    for slot, choice in plan.items():
        value = response if (choice.frame, slot) == q else choice.value
        if value and choice.frame:
            donors[slot] = int(choice.frame)
    return donors


def changed_donors(before, after, paid_slot):
    return {s: f for s, f in after.items() if s != paid_slot and before.get(s) != f}


def public_decoder(record, q, assets):
    # The counterfactual path sees one public prefix and the nominated value.
    # The official log and labels are removed before building either plan.
    frame, _, _, local = study.design.public_record(record)
    h, reader, fitted, native, saved, vocab, ref, state, heads = assets
    k = prev.base.run.partition(frame.original[0][0].key[0])
    fresh, _ = prev.snapshot.mem.new_frame(frame, q, local, fitted, h)
    (pub, past, turn), addr, prep, *_ = fresh.original
    assert past is None and turn is None and addr == q
    alpha = vocab.get(q[1], {()})
    _, legacy, _ = prev.old.menu.proposals(frame, q, local, *saved[k][:2], alpha)
    spec = study.model.questions(frame, local).get(q)
    new, _ = study.model.probe((frame, q, None, local), spec, ref, heads[(k+1)%3], alpha)
    sensors = prev.base.exp.field.channels(native, {q: frame.menu.get(q, ())}, h[0][-1]).get(q, ())
    compiled = prev.base.ENGINE.compile_one(pub, h[0], h[1], h[3], h[4], h[5], .30,
                                            trip=True, prepared=prep, address=q)
    embed = h[0][3].pca.transform(pub.embedding[None,:])[0,:8]

    def decode(value):
        raw, _ = prev.base.exp.amend(pub, q, value, compiled[2](value), prep, fresh.ordering[1], sensors, h)
        for items in (enumerate(legacy), new.items()):
            for i, probe in items:
                if probe.delta[probe.field.column(value)] > .25:
                    raw = prev.base.replace_switch(pub, q, value, prep, raw, probe, i, h)
        return prev.identity.binary.decoded(pub, q, value, raw, fresh, h, reader, embed, state)
    return pub, alpha, decode


def collect(args, roster):
    assets = (*study.inputs(args), joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),
              joblib.load(study.PARENT/'heads.joblib'))
    originals = prev.read(study.PARENT/'rows.json')
    for k in range(3):
        out = ROOT / f'fold-{k}.json'
        if out.exists():
            continue
        part = []
        for rec, old, key in zip(prev.audit.records(args.inputs), originals, roster, strict=True):
            source, history, turn = rec[0].original[0]
            assert list(source.key) == key == old['key']
            if prev.base.run.partition(key[0]) != k:
                continue
            base = old['chosen']
            q = tuple(base['q'])
            assert q in source.menu
            r = dict(key=key, q=q, labels=old['labels'], n=base['n'], branches=[])
            part.append(r)
            if not source.links:
                assert not r['labels']
                continue
            pub, alpha, decode = public_decoder(rec, q, assets)
            slot = q[1]
            # All possible reports on which this family is allowed to intervene
            # are named before observing the history. Unnamed reports keep the
            # parent policy and counts; also decode their factual branch for QA.
            names = {(), pub.current.get(slot, ()), pub.mentions.get(slot, ())}
            names.update(b.get(slot, ()) for b in pub.bank.values())
            names.update(link.cues.get(slot, ()) for link in pub.links)
            neutral = pub.bank[q[0]].get(slot, ())
            before = decode(neutral)
            before_source = active_donors(before['candidate'][0], q, neutral)
            clean = prev.base.run.base.prev.native.read_log(history, q)
            target = prev.base.run.base.prev.native.target(turn, pub)
            assert len(alpha) == r['n']
            r['gold'] = list(target[1])
            r['actions'] = [link.action for link in pub.links]
            r['named_uniform'] = len(names & alpha)
            r['named_clean'] = clean in names
            for value in sorted((names & alpha) | {clean}):
                plans = before if value == neutral else decode(value)
                donors = active_donors(plans['candidate'][0], q, value)
                changed = changed_donors(before_source, donors, slot)
                hits = {}
                for arm in ARMS:
                    pair, _, refs = prev.audit.count(plans[arm], q, value, target)
                    if value == clean:
                        assert pair == base['counts'][arm][0], (key,arm,pair,base['counts'][arm][0])
                    hits[arm] = list(refs)
                rows = []
                for i, link in enumerate(pub.links):
                    candidates = Counter(changed.values())
                    typed = Counter(f for s, f in changed.items() if s in link.cues)
                    rows.append([[f, count, typed[f]] for f, count in sorted(candidates.items())])
                r['branches'].append(dict(clean=value==clean, uniform=value in alpha,
                    eligible=value in names, neutral=value==neutral, refs=hits,
                    donors=sorted(set(donors.values())), changed=rows))
            assert sum(b['clean'] for b in r['branches']) == 1
        atomic_json(out, part)
        print('Completed terminal provenance replay for fold', k, flush=True)


def evaluate(roster):
    original = prev.read(study.PARENT/'rows.json')
    by_key = {tuple(r['key']): r for k in range(3) for r in prev.read(ROOT / f'fold-{k}.json')}
    assert set(by_key) == set(map(tuple, roster))
    counts = Counter()
    by_act = defaultdict(Counter)
    by_dialog = defaultdict(set)
    units, panels = [], []
    for key, old in zip(roster, original, strict=True):
        r = by_key[tuple(key)]
        units.append(dict(key=[(key[0],)], endpoints=r['labels']))
        data = [np.asarray(old['chosen']['counts'][arm],dtype=int) for arm in ARMS]
        oracle = data[0].copy()
        for b in r['branches']:
            with_evidence = b['eligible'] and not b['neutral']
            gain = 0
            for i, (gold, action) in enumerate(zip(r['gold'],r['actions'],strict=True)):
                if not gold:
                    continue
                refs = {arm: b['refs'][arm][i] for arm in ARMS}
                pool = {v[0] for v in b['changed'][i]}
                others_wrong = all(refs[a] != gold for a in ARMS[1:])
                wrong = refs['candidate'] != gold
                possible = with_evidence and gold in pool and wrong
                gain += possible
                if b['clean']:
                    for tag, flag in dict(labels=True, all_baselines_wrong=others_wrong,
                            all_four_wrong=others_wrong and wrong,
                            all_four_wrong_active_donor=others_wrong and wrong and gold in b['donors'],
                            all_four_wrong_changed_any=others_wrong and wrong and gold in pool,
                            all_four_wrong_changed_named=others_wrong and possible,
                            recoverable=possible, still_correct_at_risk=with_evidence and not wrong and bool(pool-{gold})).items():
                        if flag:
                            counts[tag] += 1
                            by_act[action][tag] += 1
                            by_dialog[tag].add(key[0])
            oracle[:,1] += np.asarray([b['clean'], b['uniform']], dtype=int)*gain
        panels.append([engine.point(c,r['n']) for c in [oracle,*data,]])
    stats = prev.audit.stats.comparisons(units,np.asarray(panels,dtype=float),
             dict(metrics=['state','copy_source'],controls=list(ARMS)),FAMILY)
    atomic_json(ROOT/'diagnostic.json',dict(counts=counts,dialogues={k:len(v) for k,v in by_dialog.items()},
        by_action=by_act, donor_oracle=stats, parts=[sha(ROOT/f'fold-{k}.json') for k in range(3)],
        protocol=sha(ROOT/'protocol.json')))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    roster = engine.run.ranking.check_inputs(args)
    proto = dict(code=sha(__file__), predecessor=sha(study.PARENT/'scores.json'),
        previous_verification=sha(admission.ROOT/'verification.json'),
        roster=sha(args.inputs), thresholds=prev.read(study.PARENT/'protocol.json')['thresholds'],
        population='Original rank_fit only; the previously scored dialogue partitions are excluded.',
        intervention='Hold paid address fixed. Decode against the resident estimate, then decode with the actual report at that same address. Nominate the nonzero historical donors newly assigned to any OTHER active output slot. Named reporting values are precomputed from the public prefix before seeing the log. On any unnamed value keep the previous system. Score all uniform replacement values exactly by applying named changes to the registered original counts.',
        upper='Per-reference label-informed upper bound on source gain from choosing a new donor or keeping the previous source for every individual response. This relaxes consistency, gate and state constraints, and is only an oracle. All three comparison controls keep their registered same-read output. Absolute active-donor counts are a separate factual diagnostic.',
        bootstrap='Paired original-dialogue resampling',draws=500000,family=FAMILY)
    lock = ROOT/'protocol.json'
    if not lock.exists():
        atomic_json(lock,proto)
    assert prev.read(lock)==proto
    collect(args,roster)
    evaluate(roster)


if __name__ == '__main__':
    main()
