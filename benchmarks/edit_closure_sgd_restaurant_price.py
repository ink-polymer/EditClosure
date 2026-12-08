"""Keep the active restaurant search budget through later reservation steps."""

import re

from . import edit_closure_sgd_preference_scope as preference
from .edit_closure_dialogue import ANY
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('logged_core', 'logged_with_affordability', 'logged_with_reader_correction')
TIERS = {
    'inexpensive': ('inexpensive', 'cheap', 'low priced', 'low-priced'),
    'moderate': ('moderate', 'moderately priced', 'average priced', 'average-priced'),
    'expensive': ('expensive', 'pricey', 'fancy priced', 'priced above average'),
    'very expensive': ('very expensive', 'ultra high-end', 'ultra high end'),
}
AFFORDABILITY = ('affordable', 'not very costly', 'not too expensive')
RELAX = re.compile(r'\b(?:without (?:the |a )?price (?:limit(?:ation)?|restriction)|'
                   r'no (?:specific )?(?:price|budget) (?:limit|preference)|any price range)\b')
REQUEST = re.compile(r'\b(?:find|recommend|suggest|search|look(?:ing)? (?:for|at)|want|prefer|need|make it|willing to pay)\b')
UNCERTAIN = re.compile(r'\b(?:not|never|no|too|more|less|rather than|maybe|if|unless|or|whether|between|except)\b')
PHRASES = {p: tier for tier, forms in TIERS.items() for p in forms}
MENTION = re.compile(r'\b(?:'+'|'.join(re.escape(p) for p in sorted(
    (*PHRASES, *AFFORDABILITY), key=lambda p: (-len(p), p)))+r')\b')


def price_change(user):
    """Return a new tier and its strength, or an unresolved budget revision."""
    claims = set()
    unresolved = False
    for clause in preference.CLAUSE.split(user):
        if preference.INQUIRY.search(clause) or preference.INFORMATION.search(clause):
            continue
        mentions = tuple(MENTION.finditer(clause))
        explicit_relaxation = RELAX.search(clause)
        if (explicit_relaxation and not preference.QUALIFIER.search(clause) and not mentions
                and (REQUEST.search(clause[:explicit_relaxation.start()]) or explicit_relaxation.start() == 0)):
            claims.add((ANY, False))
            continue
        uncertain = UNCERTAIN.search(MENTION.sub(' ', clause))
        for hit in mentions:
            if not REQUEST.search(clause[:hit.start()]):
                continue
            if uncertain:
                unresolved = True
                continue
            phrase = hit.group()
            claims.add((PHRASES.get(phrase, 'moderate'), phrase in AFFORDABILITY))
    tiers = {tier for tier, _ in claims}
    if unresolved or len(tiers) > 1:
        return None, False
    if tiers:
        tier, = tiers
        return tier, all(weak for _, weak in claims)
    return None


def proposals(dialogue, turn, posterior):
    output = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Restaurants_') or 'price_range' not in dialogue.slots:
        return output
    slot = dialogue.slots.index('price_range')
    domain = dialogue.domains[slot]
    codes = {tier: domain.index(name) for tier, names in TIERS.items() for name in names if name in domain[2:]}
    if ANY in domain:
        codes[ANY] = domain.index(ANY)
    held = None
    logged = False
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user = preference.normalize(item.user)
        if preference.RESET.search(user) or preference.REOPEN.search(user):
            held, logged = None, False
        if held and 'price_range' in item.earlier_call:
            logged = True
        change = price_change(user)
        if change is not None:
            tier, weak = change
            if held and held[0] == tier:
                held = (tier, held[1] and weak, held[2])
            else:
                held = (tier, weak, stamp) if tier in codes else None
                logged = False
    if not held or not logged:
        return output
    tier, weak, stamp = held
    value = codes[tier]
    edit = Edit(slot, value, (0,), 'logged_restaurant_price', stamp)
    if not weak:
        output['logged_core'] = (edit,)
    output['logged_with_affordability'] = (edit,)
    if posterior[slot].argmax() == value:
        edit = Edit(slot, value, tuple(i for i in range(len(domain)) if i != value),
                    'logged_restaurant_price_reader_agreement', stamp)
    output['logged_with_reader_correction'] = (edit,)
    return output
