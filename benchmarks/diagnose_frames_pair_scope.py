"""Measure the ceiling of complementary source identification under one logged read."""
from collections import Counter, defaultdict
from fractions import Fraction

from experiments.io import atomic_json, sha
from . import edit_closure_frames_pair_scope as model
from . import certify_frames_shared_read as limits

run, base = limits.run, limits.base
ROOT = run.ROOT / 'two-offer-scope'
FAMILY = 14144 + 128


def save(name, value):
    path = ROOT / name
    if path.exists():
        if run.trial.read(path) != value:
            raise ValueError(f"Changed evidence for {name}")
    else:
        atomic_json(path, value)


def freeze(records, corpus, rows):
    design, schedule = {}, []
    for rec, row in zip(records, rows, strict=True):
        masked = base.run.study.design.public_record(rec)
        pub, history, labels = masked[0].original[0]
        assert history is labels is None and list(pub.key) == row['key']
        d, turn = pub.key
        q = tuple(row['options'][row['chosen']]['q'])
        assert q in pub.menu
        positions = model.comparison_positions(pub)
        if len(positions) != 2:
            continue
        prior = corpus[d]['turns'][:turn]
        wizard = next((v for v in reversed(prior) if v['author'] == 'wizard'), None)
        if wizard: assert wizard['text'].casefold() == pub.previous_text
        pair, witnesses = model.candidate_scope(pub, wizard)
        fields = model.witness_fields(pub, pair, masked[3][0])
        design[pub.key] = positions, pair, fields
        schedule.append(dict(key=list(pub.key), positions=list(positions), owners=list(pair),
            scope_evidence=list(witnesses), primary=list(q), fields=[
                [list(k), [sorted(v) for v in field.values]] for k, field in sorted(fields.items())]))
    save('scope.json', schedule)
    return design


def main(args):
    read = run.trial.read
    archive = read(run.ROOT / 'scores.json')
    assert archive['rows'] == sha(run.ROOT/'rows.json')
    save('protocol.json', dict(code=sha(__file__), model=sha(model.__file__), inputs=sha(args.inputs),
        parent=sha(run.ROOT/'scores.json'), common=sha(run.ROOT/'common-admission.json'), family=FAMILY,
        design='Roster rank_fit only, native primary address fixed. Compare two request_compare positions '
        'when two legal owners, two last explicit wizard offer destinations or two uniquely named owners '
        'identify one pair without conflict. Direct witnesses separate public record values. Target-assisted '
        'upper bounds permit benefit to candidate alone. No new evaluation on old held-out data.'))
    parents, shared = base.prep.load(args)
    records = list(base.run.records_for_fit(args))
    rows = read(run.ROOT/'rows.json')
    assert len({r['key'][0] for r in rows}) == 626 and len(rows) == 4129
    corpus = base.run.data.original(args.archive)
    design = freeze(records, corpus, rows)
    common = read(run.ROOT/'common-admission.json')
    assert not common['flags']['primary']
    stats = Counter(); extra = defaultdict(Fraction); units = []; tables = defaultdict(lambda: defaultdict(list))
    details = []
    variants = ('partner_primary', 'joint_primary', 'partner_free', 'joint_free', 'joint_scope_oracle')
    for rec, parent, row in zip(records, parents, rows, strict=True):
        key = tuple(row['key']); o = row['options'][row['chosen']]; q = tuple(o['q'])
        gains = dict.fromkeys(variants, Fraction())
        if key in design:
            positions, pair, fields = design[key]
            stats['two_comparison_refs'] += 1
            if pair:
                stats['scope'] += 1; stats['has_any_witness'] += bool(fields); stats['has_primary_witness'] += q in fields
                # Read only the single preregistered primary address for this frame.
                actual, gold = base.p.old.single_cell(rec, q)
                ys = tuple(gold[1][i] for i in positions)
                stats['true_pair'] += set(ys) == set(pair)
                stats['repeated_nonzero_truth'] += bool(ys[0]) and ys[0] == ys[1]
                stats['outside_or_missing_truth'] += any(y not in pair for y in ys)
                decoder = base.p.job.verifier.direct_decoder(rec, q, shared[1])
                menu = base.p.routing.search.FrameMenu(rec, shared[1], shared[0])
                h = (parent['rotation'] + 1) % 3
                _, probes, _, _ = base.prep.prev.channel.base.owner.evaluate_at(menu,q,shared[2][h],shared[-1][h])
                alpha = shared[1][5].get(q[1], {()}); assert len(alpha) == o['n']
                totals = {a:[0,0] for a in base.run.ARMS}
                for v in sorted(alpha | {actual}):
                    plans = decoder(v, probes)
                    weight = (3*int(v==actual) + Fraction(int(v in alpha), len(alpha))) / 4
                    for a,vplan in plans.items():
                        if a in totals:
                            num = base.run.prev.audit.count(vplan, q, v, gold)[0][1]
                            totals[a][0] += num*(v==actual); totals[a][1] += num*(v in alpha)
                    curr = tuple(plans['candidate'][1][i] for i in positions)
                    partner, joint = model.paired_oracle(curr, ys, pair)
                    if q in fields and fields[q].column(v):
                        gains['partner_primary'] += weight * partner; gains['joint_primary'] += weight * joint
                    if fields:
                        # Free witness gives correct, bias-free evidence on every branch,
                        # while holding the native outputs at the primary address fixed.
                        gains['partner_free'] += weight * partner; gains['joint_free'] += weight * joint
                    gains['joint_scope_oracle'] += weight * joint
                for a, counts in totals.items():
                    assert counts == [c[1] for c in o['counts'][a]], (key,a,counts,o['counts'][a])
                details.append(dict(key=list(key),labels=list(ys),pair=list(pair),primary=list(q),
                    witness_on_factual=bool(q in fields and fields[q].column(actual)), gains={k:str(v) for k,v in gains.items()}))
        native = {a:run.prev.past.paired.point(o,a)[1] for a in base.run.ARMS}
        for name,g in gains.items():
            extra[name] += g
            for a in base.run.ARMS[1:]:
                tables[name][a].append(native['candidate'] + g - native[a])
        units.append(dict(key=[(key[0],)],endpoints=row['labels']))
    table = {name:{a:dict(**limits.interval(units, vals, FAMILY), **limits.certify(units, vals, FAMILY))
            for a,vals in controls.items()} for name,controls in tables.items()}
    save('ceilings.json',dict(schedule=sha(ROOT/'scope.json'),protocol=sha(ROOT/'protocol.json'),counts=dict(stats),
        family=FAMILY,extra={n:str(g) for n,g in extra.items()},contrasts=table,frames=details,
        meaning='Oracle may abstain or assign either permutation. Partner mode preserves an already correct '
        'anchor. Only the primary variant requires a discriminating observed response at the paid address. '
        'Free variants freeze native predictions and let any public witness succeed for free on every branch.'))
    print(dict(stats), {k:float(v) for k,v in extra.items()}, flush=True)
    print({n:(d['trippy_mpnet']['delta_pp'], d['trippy_mpnet']['lower']) for n,d in table.items()}, flush=True)


if __name__=='__main__':
    main(base.prep.prev.prev.parser().parse_args())
