"""Remove venue attributes from offers already tied to legal history addresses."""

from collections import defaultdict
import re

from . import edit_closure_destination_choice as choice


RECOMMENDATION = re.compile(r'(?:you |(?:try it|eat|dine|stay) (?:at|in) |go to |high end hotel |the ){0,3}')
AMOUNT = r'\d+(?: \d+)?'
RATING = rf'(?:with (?:a )?(?:rating|score) of|rated|rated at) {AMOUNT}(?: points)?'
PRICE = (r'(?:with (?:a |an )?(?:(?:ticket )?price(?: of)?|ticket of|per capita consumption of)|'
         rf'at (?:the )?price of|for) {AMOUNT} yuan(?: per (?:person|capita))?')
ATTRIBUTE = re.compile(rf'(?:(?:hotel|restaurant|attraction) )?(?:{RATING}|{PRICE})')


def normalized_offer(raw, declared, vocabulary):
    """Accept a unique registered name with a bounded rating or price phrase."""
    previous = choice.offer_name(raw, declared, vocabulary)
    if raw in vocabulary or previous != raw:
        return previous
    support = []
    for name in declared & vocabulary.keys():
        match = re.fullmatch(rf'(?:(.*?) )?{re.escape(name)}(?: (.*))?', raw)
        if match is None:
            continue
        prefix, suffix = match.groups()
        if prefix and not RECOMMENDATION.fullmatch(prefix+' '):
            continue
        if suffix and not ATTRIBUTE.fullmatch(suffix):
            continue
        support.append(name)
    return support[0] if len(support) == 1 else raw


def extend(menu, prefix, fields, extractor, cutoff, origin):
    """Keep the base menu's legal addresses while correcting their public display names."""
    if len(menu) <= 1:
        return menu, ()
    history = tuple(row for row in prefix if row[0] < cutoff)
    lines = {t: choice.canonical(text) for t, _, text in history}
    legal = tuple(q for q in fields if q[1] in lines)
    declared, offers = choice.fragment.earlier.proven_venues(history, legal, lines, extractor)
    given = defaultdict(set)
    for name, addresses in declared.items():
        for q in addresses:
            given[q].add(name)
    groups, edits = defaultdict(list), []
    for venue in menu[1:]:
        for q in venue.addresses:
            assert q in legal
            name = venue.name
            if offers.get(q) == name:
                name = normalized_offer(name, given[q], extractor.venue_counts[q[0]])
            if name != venue.name:
                edits.append((q, venue.name, name))
            if not choice.fragment.pair.witness.same_name(name, origin.surface):
                groups[q[0], name].append(q)
    expanded = tuple(choice.Choice(domain, name, tuple(sorted(addresses)))
                     for (domain, name), addresses in sorted(groups.items()))
    return (None, *expanded), tuple(edits)
