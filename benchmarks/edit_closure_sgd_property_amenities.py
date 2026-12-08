"""Ground new property search preferences separately from listing inquiries."""

import re

from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_boolean_requests as generic
from . import edit_closure_sgd_channel_dominance as routing


MODES = ('search_fill', 'search_write', 'search_and_query', 'search_and_query_route')
_PETS = r'\bpets?\b'
_FURNISHED = r'\b(?:furnished|unfurnished|furniture)\b'
_SUBJECTS = {'pets_allowed': re.compile(_PETS), 'furnished': re.compile(_FURNISHED)}
_PHRASES = {
    'pets_allowed': re.compile(r'\b(?:pet[- ]friendly|allow(?:s|ing)? pets|pets (?:are |will be |being |must be )?allowed|'
                               r'allow(?:s|ing)? (?:a |my |our )?(?:pet|dog|cat)|pets? (?:are )?welcome)\b'),
    'furnished': re.compile(r'\b(?:furnished|furniture)\b'),
}
_ACT = re.compile(r'\b(?:find|look (?:for|up)|locate|search(?: for)?|recommend|see (?:some )?other options)\b')
_DECLARATION = re.compile(r"^\s*(?:i|we) (?:want|need|prefer|am looking for|are looking for|would like)\b")
_OTHER = re.compile(r'^(?:is|are) there (?:any |some )?(?:others?|another|other|additional|alternatives?)\b')
_FRAGMENT = re.compile(r'^(?:some(?:thing)?|one|any|a place|a property|an apartment)\b')
_CONTACT = re.compile(r'\b(?:contact|call|phone|email|speak (?:to|with))\b')
_INQUIRY = re.compile(r'\b(?:how many|know (?:if|whether)|ask (?:if|whether)|tell (?:me )?(?:if|whether)|'
                      r'phone (?:number|contact)|which phone number)\b')
_CURRENT_QUERY = re.compile(r'\b(?:(?:at|for) (?:it|this|that) (?:location|property|apartment|place)?|'
                            r'(?:this|that|the) (?:location|property|apartment|place)|there)\b')
_NEGATIVE = re.compile(r'\b(?:not|no|never|without|only if|unless|or|whether|if|rather than)\b')


def required(user):
    """Identify active new-search attributes from the current user utterance."""
    votes = {}
    started = False
    contact = bool(_CONTACT.search(user))
    for sentence in generic.boolean.CLAUSES.findall(user):
        clause = sentence.strip().rstrip('.?!')
        if not clause or _INQUIRY.search(clause) or _NEGATIVE.search(clause):
            continue
        searching = bool(_ACT.search(clause) or _OTHER.search(clause) or
                         (_DECLARATION.search(clause) and not contact))
        continued = started and bool(_FRAGMENT.search(clause))
        if searching or continued:
            for name, pattern in _PHRASES.items():
                if pattern.search(clause):
                    votes[name] = True
        started |= searching
    return votes


def evidence(dialogue, turn):
    if not dialogue.service.startswith('Homes_'):
        return {}, {}
    user = generic.preference.normalize(dialogue.turns[turn].user)
    current = required(user)
    logged = {name for line in dialogue.turns[:turn+1] for name in line.earlier_call}
    previous = set()
    for line in dialogue.turns[:turn]:
        previous.update(required(generic.preference.normalize(line.user)))
    inquiries = {}
    for name, topic in _SUBJECTS.items():
        if name in current or name in logged or name in previous or not topic.search(user):
            continue
        scoped_questions = [s for s in generic.boolean.CLAUSES.findall(user) if s.endswith('?')]
        if any(_CURRENT_QUERY.search(s) and not (_ACT.search(s) or _OTHER.search(s))
               and (topic.search(s) or re.search(r'\b(?:is it|are they)\b', s)) for s in scoped_questions):
            inquiries[name] = False
    write = {i: domain.index('true') for i, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
             if name in current and set(domain[2:]) == {'true', 'false'}}
    clear = {i: 0 for i, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
             if name in inquiries and set(domain[2:]) == {'true', 'false'}}
    return write, clear


def responses(domains, grid, history, before, original, protected, incumbent, facts, turn, margin):
    required, unowned = facts
    fill = tuple(closure.unread.Edit(i, v, (0,), 'property_search', turn) for i, v in required.items())
    write = tuple(closure.unread.Edit(i, v, tuple(range(len(domains[i]))), 'property_search', turn)
                  for i, v in required.items())
    clear = tuple(closure.unread.Edit(i, v, tuple(range(2, len(domains[i]))), 'listing_inquiry', turn)
                  for i, v in unowned.items())
    panels = [[closure.apply(a, b, grid, paid, protected, edits)
               for a, b, (paid, _) in zip(before, original, history, strict=True)]
              for edits in (fill, write, (*write, *clear))]
    active = {i: v for i, v in (required | unowned).items() if protected.get(i, v) == v}
    alternate = routing.choose(panels[-1], grid, history, incumbent, active, {}, margin)
    return dict(zip(MODES, [(p, incumbent) for p in panels]+[(panels[-1], alternate)], strict=True))
