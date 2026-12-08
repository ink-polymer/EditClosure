"""Joint training-fold source calibration from agreement with one public field prediction."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_frames_read_attribution as audit
from . import edit_closure_frames_pair_response as pair

base, snapshot = audit.base, audit.snapshot
FAMILY = audit.FAMILY + 128


@dataclass
class Agreement:
    value: tuple

    def column(self, report):
        return int(report == self.value)


@dataclass
class Probe:
    field: Agreement
    ids: list
    posterior: np.ndarray
    predicted: list
    delta: np.ndarray


def read_design(frame, q, local, guess, confidence, alphabet):
    pub = frame.original[0][0]
    ids = list(frame.original[2][1][2])
    starts = frame.original[2][2][True][1]
    owner, slot = q
    public_values = {f:pub.bank[f].get(slot, ()) for f in pub.frames}
    frequency = sum(v == guess for v in public_values.values()) / len(public_values)
    nu = int(guess in alphabet) / len(alphabet)
    bg = np.clip(confidence, 1.e-4, 1.-1.e-4)
    designs = []
    for link, real_start in zip(pub.links,starts,strict=True):
        cue = link.cues.get(slot, ())
        matches_cue = bool(set(cue) & set(guess))
        rows = []
        for f in ids:
            own = f == owner
            start = f == real_start
            in_slot = f in pub.bank and slot in pub.bank[f]
            agrees = in_slot and public_values[f] == guess
            kin = (local[1].get(f) == owner or local[1].get(owner) == f) if f else False
            x = [1., confidence, frequency, bool(guess), bool(cue), matches_cue,
                 own, start, own and start, in_slot, agrees, bool(f and f == pub.frames[-1]), kin,
                 own * matches_cue, start * matches_cue, agrees * matches_cue, own * confidence,
                 start * confidence, agrees * confidence, kin * confidence, own * frequency,
                 own * bool(link.cues), own * (owner==real_start), f==0,
                 pub.similarity.get(f, 0.), own * pub.similarity.get(f, 0.)]
            for action in ('switch_frame','request_compare'):
                x.extend((link.action==action, own and link.action==action, agrees and link.action==action,
                          start and link.action==action))
            rows.append(x)
        block = np.asarray(rows, dtype=float)
        designs.append(np.stack((np.zeros_like(block), block), axis=1))
    return designs, np.array([1-bg,bg]), np.array([1-nu,nu])


def fit_channel(records, imputer, vocab):
    samples = []
    for frame, q, _, local in records:
        pub, past, turn = frame.original[0]
        if not pub.links:
            continue
        labels = base.run.base.prev.native.target(turn,pub)[1]
        ids = list(frame.original[2][1][2])
        guess, conf = audit.estimate(pub,q,local,imputer)
        actual = base.run.base.prev.native.read_log(past,q)
        xs, bg, noise = read_design(frame,q,local,guess,conf,set(vocab.get(q[1],((),))))
        for x, p, label in zip(xs,frame.ordering[1],labels,strict=True):
            samples.append((x,bg,p,noise,ids.index(label),int(actual==guess),1/len(labels)))
    return pair.train(samples)


def probes(frame, q, local, imputer, head, vocab):
    pub = frame.original[0][0]
    guess, conf = audit.estimate(pub,q,local,imputer)
    field = Agreement(guess)
    ids = list(frame.original[2][1][2])
    starts = frame.original[2][2][True][1]
    xs, bg, noise = read_design(frame,q,local,guess,conf,set(vocab.get(q[1],((),))))
    out = []
    for x, p, initial in zip(xs,frame.ordering[1],starts,strict=True):
        conditional = .75 * pair.predict(x,bg,head) + .25 * noise
        joint = conditional.T * p
        mass = joint.sum(axis=1)
        post = joint / mass[:,None]
        np.testing.assert_allclose(mass @ post, p, atol=1.e-12)
        answers = [base.exp.field.move(p,row,ids.index(initial)) for row in post]
        out.append(Probe(field,ids,post,[ids[j] for j,_ in answers],np.array([gap for _,gap in answers])))
    return field, out


def decoded(pub, q, value, raw, fresh, heads, reader, embed, snapshot_head):
    prep = fresh.original[2]
    menu = base.run.plans.rank.menu(pub,q,value,raw,prep[1],heads[2],embed,rules=True)
    selected, _, _ = base.run.plans.rank.decide(menu,reader.predict_proba(menu.features)[:,1])
    refs, _ = snapshot.shared.paired_exchange.exchange(pub,prep[1][2],*fresh.ordering,
                                                       prep[2][True][1],selected[1],raw[3])
    choices = snapshot.candidates(pub,q,value,menu,(selected[0],refs),raw,embed)
    p = snapshot_head.predict_proba(np.asarray(choices.x,dtype=np.float32)) if choices.x else []
    chosen, _ = snapshot.decide(choices,p)
    return {'candidate':(chosen,choices.refs),'fixed_plan':raw[1][True][0],
            'rules_on_independent':raw[0]['rules_on_independent'],'trippy_mpnet':raw[0]['trippy_mpnet']}


def replay(frame, q, sensors, local, old, heads, fitted, reader, state, estimator, channel, vocab):
    pub0, past, turn = frame.original[0]
    assert tuple(old['key']) == pub0.key and tuple(old['q']) == q
    arms = audit.ARMS
    counts = {a:np.asarray([old['branches'][a]['actual'],old['branches'][a]['uniform']],dtype=int).copy() for a in arms}
    diagnostics = dict(factual_proposals=0, reachable_proposal=False, consequential_clean_source=0)
    if pub0.links:
        field, options = probes(frame,q,local,estimator,channel,vocab)
        active = [[i for i,b in enumerate(options) if b.delta[k] > .25] for k in range(2)]
        alpha = set(vocab.get(q[1],((),)))
        actual = base.run.base.prev.native.read_log(past,q)
        assert old['alphabet'] == len(alpha)
        branches = [(v,active[field.column(v)]) for v in sorted(alpha | {actual}) if active[field.column(v)]]
        diagnostics.update(factual_proposals=len(active[field.column(actual)]),reachable_proposal=bool(branches))
        if branches:
            fresh, _ = snapshot.mem.new_frame(frame,q,local,fitted,heads)
            (pub, _, _), _, prep, *_ = fresh.original
            gold = base.run.base.prev.native.target(turn,pub)
            compiled = base.ENGINE.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],
                                               .30,trip=True,prepared=prep,address=q)
            embed = heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
            for val, indices in branches:
                raw, _ = base.exp.amend(pub,q,val,compiled[2](val),prep,fresh.ordering[1],sensors,heads)
                original = decoded(pub,q,val,raw,fresh,heads,reader,embed,state)
                for i in indices:
                    raw = base.replace_switch(pub,q,val,prep,raw,options[i],i,heads)
                revised = decoded(pub,q,val,raw,fresh,heads,reader,embed,state)
                for a in arms:
                    before, _, old_refs = audit.count(original[a],q,val,gold)
                    after, _, new_refs = audit.count(revised[a],q,val,gold)
                    if val == actual:
                        assert before == old['branches'][a]['actual']
                        if a=='candidate':
                            diagnostics['consequential_clean_source'] = sum(bool(y) and u!=v for y,u,v in zip(
                                gold[1],old_refs,new_refs,strict=True))
                    delta = np.subtract(after,before)
                    counts[a] += np.outer([val==actual,val in alpha],delta)
    return dict(key=pub0.key, q=q, fold=old['fold'], labels=old['labels'], alphabet=old['alphabet'],
                counts={a:b.tolist() for a,b in counts.items()}, **diagnostics)


def main():
    p = ArgumentParser(description=__doc__)
    for key in ('archive','cache','weights','inputs','parent','output'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    prior = json.loads((args.parent/'protocol.json').read_text())
    original = json.loads((args.parent/'scores.json').read_text())
    assert (prior['inputs'],prior['archive'],prior['reader']) == (sha(args.inputs),sha(args.archive),sha(args.cache/'dstc9-250.npz'))
    assert prior['runner'] == sha(audit.__file__) and original['rows'] == sha(args.parent/'rows.json')
    atomic_json(args.output/'protocol.json',dict(runner=sha(__file__),parent=sha(args.parent/'scores.json'),
        source='One historical observation per training frame, shared by the imputer and source channel. A binary event reports agreement with its public prediction.',
        training='For each held dialogue rotation, both the imputer and source channel are fitted only on the other rotations. Frozen end-to-end state decoder and MPNet.',
        primary='Source vs previous decoder at identical address, adjusted lower > 0; state point >= 0 before promotion.',
        addresses='Previously committed anchor for every arm, calibrate source evidence at fixed read.',
        thresholds=prior['thresholds'],family=FAMILY,draws=500000,scope='all rank_fit',controls=[*audit.ARMS[1:],'previous_at_address']))
    h, split, reader, _, fitted = audit.training.inputs(args)
    vocab = h[0][-1]
    blob = base.old.PARENT/'snapshot-head.joblib'
    assert sha(blob) == prior['states']
    state = joblib.load(blob)
    estimators = audit.fit_memory(args.inputs,split['roster']['rank_fit'])
    examples = [row for row in audit.records(args.inputs) if row[0].original[0][0].links]
    channels = {k:fit_channel((r for r in examples if base.run.partition(r[0].original[0][0].key[0])!=k),
                              estimators[k],vocab) for k in range(3)}
    del examples
    archive = json.loads((args.parent/'rows.json').read_text())
    results, values, units = [], [], []
    for row, old in zip(audit.records(args.inputs),archive,strict=True):
        k = old['fold']
        current = replay(*row,old,h,fitted,reader,state,estimators[k],channels[k],vocab)
        n = current['alphabet']
        outcomes = [.75*np.asarray(a)+.25*np.asarray(b)/n for a,b in current['counts'].values()]
        base_score = old['branches']['candidate']
        outcomes.append(.75*np.asarray(base_score['actual'])+.25*np.asarray(base_score['uniform'])/n)
        values.append(outcomes)
        units.append(dict(key=[(old['key'][0],)],endpoints=old['labels']))
        results.append(current)
    atomic_json(args.output/'rows.json',results)
    report = audit.stats.comparisons(units,np.asarray(values),dict(metrics=['state','copy_source'],
                                   controls=[*audit.ARMS[1:],'previous_at_address']),FAMILY)
    atomic_json(args.output/'scores.json',dict(comparisons=report,rows=sha(args.output/'rows.json'),
                frames=len(results),dialogues=len(split['dialogues']['rank_fit'])))
    print(report,flush=True)


if __name__ == '__main__':
    main()
