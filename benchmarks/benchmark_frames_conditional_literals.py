"""Conditional-literal source fit and fixed-address, one-read comparison on rank_fit."""
from collections import Counter, defaultdict

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import edit_closure_frames_conditional_literals as literal
from . import audit_frames_clean_marginal as bounds

prep = literal.prev
run, p = prep.run, prep.p
ROOT = prep.ROOT / "within-response-ranking"
FAMILY = prep.FAMILY + 128
ARMS = (*run.ARMS, "coarse_ranking", "split_without_fit", "independent_joint_veto",
        "trippy_joint_veto", "branch_oracle", "previous_policy")


def designs(rec, q, priors, assets):
    menu = p.routing.search.FrameMenu(rec, assets, priors)
    tests, ds = prep.prev.prev.features(rec, priors, assets, [q])
    if not ds:
        return menu, tests, ds, {}
    k = run.prev.base.run.partition(menu.pub.key[0])
    alpha = assets[5].get(q[1], {()})
    table = run.prev.identity.field_values(menu.pub, q, menu.local, assets[4][k][0], alpha)
    return menu, tests, ds, {i: literal.split(menu, q, d, table, alpha) for (_, i), d in ds.items()}


def train(args, parents, priors, assets):
    assignments = run.prev.read(p.ROOT / "source-schedule.json")
    examples = defaultdict(list)
    for rec, row, s in zip(run.records_for_fit(args), parents, assignments, strict=True):
        assert row["key"] == s["key"]
        q = tuple(s["q"])
        menu, _, ds, splits = designs(rec, q, priors, assets)
        if not ds:
            continue
        value, (_, refs) = p.old.single_cell(rec, q)
        for (_, i), d in ds.items():
            split = splits[i]
            col = split.field.column(value)
            take = split.bins == split.bins[col]
            source = d.test.ids.index(refs[i])
            examples[row["rotation"]].append((split.features[source, take], split.offset[take],
                                              int(take[:col].sum()), 1. / len(ds)))
    return {k: literal.fit(rows) for k, rows in examples.items()}


def collect(rec, row, q, h, shared, weight, counter):
    priors, assets, heads, orig, extra, association, legacy = shared
    menu, tests, ds, splits = designs(rec, q, priors, assets)
    opt, previous, _, _ = prep.prev.channel.base.owner.evaluate_at(menu, q, heads[h], legacy[h])
    base = run.route.run_action(rec, row, opt, previous, assets)
    counts = {a: np.asarray(base["counts"].get(a, base["counts"]["candidate"])).copy() for a in ARMS}
    counts["independent_joint_veto"] = counts["rules_on_independent"].copy()
    counts["trippy_joint_veto"] = counts["trippy_mpnet"].copy()
    if not ds:
        return counts, base["n"]
    value, truth = p.old.single_cell(rec, q)
    estimates = prep.prev.channel.base.estimates(tests, orig[h])
    other = prep.prev.channel.additional_estimates(ds, extra[h])
    paired = prep.prev.channel.base.owner.paired_priors(menu, heads[h][0])
    options = defaultdict(dict)
    for key, d in ds.items():
        i, t = key[1], d.test
        pr = paired[i]
        public = np.asarray(priors[menu.pub.key, i]["p"])
        clean, noisy = prep.prev.association.instance(d, pr, estimates[key], other[key]).project(association[h])
        coarse = prep.prev.channel.posterior(d, pr, public, clean, noisy)
        fine = splits[i]
        actual, obs = fine.field.column(value), d.field.column(value)
        detailed, full = literal.refine(d, clean, pr, public, fine, weight)
        _, blind = literal.refine(d, clean, pr, public, fine, np.zeros_like(weight))
        for b in range(3):
            np.testing.assert_allclose(full[1][fine.bins == b].sum(axis=0), noisy[b], atol=1e-10)
        g = t.ids.index(truth[1][i])
        if g and g != t.inc:
            counter["wrong_with_test"] += 1
            if t.mask[g] and max(pr[g] - pr[t.inc], public[g] - public[t.inc]) <= .25:
                counter["physically_supported_wrong"] += 1
                coarse_can = bounds.can_rank(pr, g, t.inc, clean[obs].sum(), d.noise[obs])
                fine_can = literal.can_correct(clean[obs].sum(axis=0), pr, g, t.inc,
                                               detailed[actual].sum(), fine.noise[actual])
                counter["coarse_possible"] += coarse_can
                counter["fine_possible_with_coarse_frozen"] += fine_can
                counter["only_fine_possible"] += fine_can and not coarse_can
                counter["only_coarse_possible"] += coarse_can and not fine_can
                learned = full[0].predicted[actual] == t.ids[g] and full[0].delta[actual] > .25
                assert not learned or fine_can
                counter["fine_learned_correct_on_factual"] += int(learned)
                counter["coarse_learned_correct_on_factual"] += int(coarse[0].predicted[obs] == t.ids[g]
                                                                    and coarse[0].delta[obs] > .25)
        if g:
            counter["scored_source_tests"] += 1
            for a, prob in [("fine", full), ("blind", blind), ("coarse", coarse)]:
                resp = obs if a == "coarse" else actual
                weights = .25 * (d.noise if a == "coarse" else fine.noise).copy()
                weights[resp] += .75
                counter[a + "_log_loss"] -= float(weights @ np.log(np.maximum(prob[0].posterior[:, g], 1e-15)))
        for a, prob in [("candidate", full), ("coarse_ranking", coarse), ("split_without_fit", blind)]:
            if prob[0].delta.max() > .25:
                options[a][i] = (prob, t)
    if not options:
        return counts, base["n"]
    decoder = p.job.verifier.direct_decoder(rec, q, assets)
    alphabet = assets[5].get(q[1], {()})
    for report in sorted(alphabet | {value}):
        selections = {}
        for a, alternatives in options.items():
            best = .25
            for i, ((probe, joint, _), t) in sorted(alternatives.items()):
                if i in previous and previous[i].delta[previous[i].field.column(report)] > .25:
                    continue
                b = probe.field.column(report)
                if probe.delta[b] > best:
                    selections[a] = i, t, probe, joint[b], b
                    best = probe.delta[b]
        if not selections:
            continue
        original = decoder(report, previous)
        def hits(plan):
            return np.asarray(run.prev.audit.count(plan, q, report, truth)[0])
        def add(name, chosen, start):
            counts[name] += np.outer([report == value, report in alphabet], chosen - start)
        for a, (i, t, probe, joint, b) in selections.items():
            moved = decoder(report, {**previous, i: probe})
            def decide(before, after):
                return prep.prev.channel.base.choose_closed(joint, t, q, report, before, after)
            start = original["candidate"]
            move = moved["candidate"]
            if (start[1][i] != t.ids[t.inc] or move[1][i] != probe.predicted[b]
                    or any(x != y for j, (x, y) in enumerate(zip(start[1], move[1], strict=True)) if j != i)):
                move = start
            chosen = decide(start, move)
            add(a, hits(chosen), hits(start))
            if report == value:
                counter[a + "_attempts"] += 1
                change = hits(chosen)[1] - hits(start)[1]
                counter[a + "_new_correct"] += int(change > 0)
                counter[a + "_new_errors"] += int(change < 0)
            if a != "candidate":
                continue
            add("branch_oracle", np.maximum(hits(move), hits(start)), hits(start))
            for name, veto in [("rules_on_independent", "independent_joint_veto"),
                               ("trippy_mpnet", "trippy_joint_veto")]:
                before = original[name]
                if name == "trippy_mpnet":
                    refs = list(before[1])
                    refs[i] = int(probe.predicted[b])
                    after = before[0], refs
                else:
                    after = moved[name]
                add(name, hits(after), hits(before))
                add(veto, hits(decide(before, after)), hits(before))
    return counts, base["n"]


def main(args):
    read = run.prev.read
    parent_lock = read(prep.ROOT / "choices.json")
    schedule = read(prep.ROOT / "schedule.json")["entries"]
    prior_scores = read(prep.ROOT / "scores.json")
    assert sha(prep.ROOT / "choices.json") == prior_scores["choices"]
    assert sha(prep.ROOT / "rows.json") == prior_scores["rows"]
    assert sha(prep.ROOT / "schedule.json") == parent_lock["receipts"]["schedule.json"]
    protocol = dict(code=sha(__file__), model=sha(literal.__file__), choices=prior_scores["choices"],
                    inputs=sha(args.inputs), source=sha(p.ROOT / "source-schedule.json"), family=FAMILY,
                    design="Freeze the previous primary address for every frame. Train conditional likelihood "
                    "of the precise public literal vs unknown within its old coarse class, using only the "
                    "old source-fitting allocation and original reference labels. Preserve the full old "
                    "joint of coarse return, source and terminal predicate. Integrate exactly one 25% "
                    "uniform corruption. At each response nominate the physically supported direct reference "
                    "with largest licensed posterior margin over its incumbent; break ties by reference order. "
                    "Keep already licensed moves. Apply the same evidence to all matched controls. Compare a "
                    "coarse-only and a public-imputer-only split decoder. Use the original 0.25/0.02/0.30 gates "
                    "and 500000 paired dialogue replicates with cumulative correction. Train-fold diagnosis.")
    if not (ROOT / "protocol.json").exists():
        atomic_json(ROOT / "protocol.json", protocol)
    assert read(ROOT / "protocol.json") == protocol
    parents, shared = prep.load(args)
    if not (ROOT / "frozen.json").exists():
        fitted = train(args, parents, *shared[:2])
        with atomic_binary(ROOT / "models.joblib", replace=False) as f:
            joblib.dump({k: v[0] for k, v in fitted.items()}, f, compress=3)
        atomic_json(ROOT / "frozen.json", dict(protocol=sha(ROOT / "protocol.json"),
                    weights=sha(ROOT / "models.joblib"), fits={k: v[1] for k, v in fitted.items()}))
    lock = read(ROOT / "frozen.json")
    assert lock["protocol"] == sha(ROOT / "protocol.json") and lock["weights"] == sha(ROOT / "models.joblib")
    models = joblib.load(ROOT / "models.joblib")
    print("Conditional literal heads frozen", lock["fits"], flush=True)
    old_rows = read(prep.ROOT / "rows.json")
    totals, rows, matrix, units = Counter(), [], [], []
    for rec, r, s, c, old in zip(run.records_for_fit(args), parents, schedule,
                                 parent_lock["choices"], old_rows, strict=True):
        assert r["key"] == s["key"] == c["key"] == old["key"]
        previous = old["options"][c["chosen"]]
        q = tuple(s["evaluate"][c["chosen"]]["q"])
        assert previous["q"] == list(q)
        h = (s["rotation"] + 1) % 3
        counters = Counter()
        counts, n = collect(rec, r, q, h, shared, models[h], counters)
        assert n == previous["n"]
        counts["previous_policy"] = np.asarray(previous["counts"]["candidate"])
        # Keep signed numbers, including accumulated losses.
        totals.update(counters)
        units.append(dict(key=[(r["key"][0],)], endpoints=r["endpoints"]))
        matrix.append([run.engine.point(counts[a].tolist(), n) for a in ARMS])
        rows.append(dict(key=r["key"], labels=r["endpoints"], q=q, n=n, rotation=s["rotation"],
                         counts={a: v.tolist() for a, v in counts.items()}, diagnosis=dict(counters)))
    atomic_json(ROOT / "rows.json", rows)
    report = run.prev.audit.stats.comparisons(units, np.asarray(matrix, dtype=float),
                                              dict(metrics=["state","copy_source"], controls=ARMS[1:]), FAMILY)
    atomic_json(ROOT / "scores.json", dict(results=report, diagnosis=totals, family=FAMILY,
                rows=sha(ROOT / "rows.json"), frozen=sha(ROOT / "frozen.json")))
    print(totals, flush=True)


if __name__ == "__main__":
    main(prep.prev.prev.parser().parse_args())
