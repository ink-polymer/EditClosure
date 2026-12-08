"""Find a past offer by one visible attribute and check its owner using a different field."""
from collections import defaultdict
from dataclasses import dataclass
import re

from . import edit_closure_frames_unbound_quote as clause

tagged = clause.tagged
IDENTIFIERS = tagged.IDENTIFIERS
ELLIPSIS = re.compile(r"\b(yes|no|please|sure|that|those|these|both|each|either|it|they|them|this)\b")
PAIR = re.compile(r"\s+(?:and|or|versus|vs\.?)\s+", re.I)


def family(slot):
    if slot in {"or_city", "dst_city"}:
        return "city"
    if slot in {"str_date", "end_date"}:
        return "date"
    if slot in {"price", "budget"}:
        return "money"
    return slot


def positive(values):
    return frozenset(v for v in values if tagged.owner.affirmative(v))


@dataclass
class Offer:
    turn: int
    owner: int
    facts: dict
    context: dict


def literal_hits(text, claims):
    props = clause.properties(text, {0: claims})
    return {s: hits for s, vals in claims.items() if s in props
            and (hits := frozenset(v for v in vals if props[s].matches((v,))))}


def offers(pub, prefix, events):
    """Only role, text, public write destinations and public creation times enter the index."""
    births = defaultdict(set)
    for f, t in pub.created.items():
        if f in pub.frames:
            births[t].add(f)
    by_turn = defaultdict(lambda: defaultdict(dict))
    for slot, writes in events.items():
        if slot not in IDENTIFIERS:
            continue
        for w in writes:
            assert w.turn < pub.key[1]
            vals = positive(w.value)
            if vals and w.speaker == "wizard":
                f = w.destination or 0
                a = by_turn[w.turn][f]
                a[slot] = a.get(slot, frozenset()) | vals
    last_user = ""
    indexed = []
    for k, (speaker, text) in enumerate(prefix):
        if speaker == "user":
            last_user = text
            continue
        tagged_facts = by_turn[k]
        owners = births[k] | (set(tagged_facts) - {0})
        for f in sorted(owners.intersection(pub.frames)):
            direct = tagged_facts.get(f, {})
            if len(owners) == 1:
                direct = {**tagged_facts.get(0, {}), **direct}
            # Require the offer itself to contain the stated value. Multiple owners
            # share neither a free write nor an unassigned following text clause.
            facts = literal_hits(text, direct)
            if not facts:
                continue
            context = clause.properties(last_user, pub.bank) if len(owners) == 1 else {}
            indexed.append(Offer(k, f, facts, context))
    return indexed


def compatible(a, b):
    return bool(a.tokens & b.tokens or a.tests & b.tests or
                a.matches(b.tokens) or b.matches(a.tokens))


def anchors(pub, i, prefix):
    link = pub.links[i]
    peers = [j for j, item in enumerate(pub.links) if item.action == link.action]
    def attrs(text):
        return clause.properties(text, pub.bank)
    cues = {s: clause.Property(positive(v), frozenset()) for s, v in link.cues.items()
            if s in IDENTIFIERS and positive(v)}
    if cues:
        return cues, "link_attribute"
    if len(peers) > 1:
        parts = PAIR.split(pub.text)
        if len(parts) == len(peers):
            keys = [attrs(p) for p in parts]
            if all(keys):
                return keys[peers.index(i)], "ordered_mention"
        return {}, ""
    current = attrs(pub.text)
    if current:
        return current, "current_attribute"
    if not (ELLIPSIS.search(pub.text) or link.action == "request"):
        return {}, ""
    # Use only the most recent substantive predicate from the preceding exchange.
    for speaker, text in reversed(prefix[-2:]):
        inherited = attrs(text)
        if inherited:
            return inherited, "prior_" + speaker
    return {}, ""


def candidates(pub, prefix, events, priors):
    if not pub.links:
        return {}
    assert len(prefix) == pub.key[1]
    historical = offers(pub, prefix, events)
    menu = set(pub.menu)
    most_recent = max((j for j, (s, _) in enumerate(prefix) if s == "wizard"), default=-1)
    just_written = {(w.destination, s) for s, seq in events.items() for w in seq
                    if w.turn == most_recent and w.destination}
    result = defaultdict(dict)
    for i, link in enumerate(pub.links):
        anchor, reason = anchors(pub, i, prefix)
        if not anchor:
            continue
        info = priors[pub.key, i]
        inc = info["start"]
        if not inc:
            continue
        for offer in historical:
            f = offer.owner
            if f == inc:
                continue
            # Require an attribute for the lookup and a separate semantic field
            # for the observation. One date mentioned under two slots remains one clue.
            direct = {s for s, a in anchor.items() if a.matches(offer.facts.get(s, ()))}
            inherited = {s for s, a in anchor.items() if s not in offer.facts and s in offer.context
                         and compatible(a, offer.context[s])}
            if not (direct or inherited):
                continue
            for slot, wanted in offer.facts.items():
                matched = {s for s in direct | inherited if family(s) != family(slot)
                           and not anchor[s].matches(wanted)}
                if not matched:
                    continue
                old = positive(pub.bank.get(inc, {}).get(slot, ()))
                if not old or old & wanted:
                    continue
                sig = tagged.Signature(wanted, old)
                for who in (inc, f):
                    q = who, slot
                    if q not in menu or q in just_written:
                        continue
                    feat = dict(reason=reason, slot=slot, act=link.action, read_target=who == f,
                                direct=len(matched & direct), inherited=len(matched & inherited),
                                age=1/(pub.key[1]-offer.turn), from_earlier_reply=offer.turn < most_recent,
                                anchor_in_inc=any(anchor[s].matches(pub.bank.get(inc, {}).get(s, ())) for s in matched),
                                similarity=pub.similarity.get(f, 0.), prior=float(info["p"][info["ids"].index(f)]))
                    key = i, f, sig
                    question = tagged.Question(i, f, inc, q, sig, feat)
                    prev = result[q].get(key)
                    priority = feat["direct"], feat["inherited"], feat["age"]
                    if prev is None or priority > prev[0]:
                        result[q][key] = priority, question
    return {q: [x[1] for x in vals.values()] for q, vals in result.items()}


def from_record(rec, corpus, priors):
    pub, history, target = rec[0].original[0]
    assert history is target is None
    d, t = pub.key
    prefix = [(v["author"], v["text"].casefold()) for v in corpus[d]["turns"][:t]]
    return candidates(pub, prefix, rec[3][0], priors)
