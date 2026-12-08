"""Learn venue mentions from full public prefixes and confirmation context."""

from collections import defaultdict
from functools import lru_cache
from math import log1p
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .edit_closure_entities import VENUE_REFERENCES, canonical, release_values
from .edit_closure_open_spans import visible_prefix
from .edit_closure_route_evidence import Endpoint, RouteEvidence


CONFIRM = re.compile(r'\b(?:sounds good|that works|yes|thanks|book it|i will take|that one|perfect|great)\b',re.I)
DECLINE = re.compile(r'\b(?:no|another|something else|different|instead|not interested)\b',re.I)
OFFER = re.compile(r'\b(?:recommend|found|suggest|there is|available|can try|located|named)\b',re.I)


class VenueEvidence(RouteEvidence):
    def __init__(self, places, venue_counts):
        super().__init__(places,venue_counts)
        self.venue_counts = venue_counts

    @lru_cache(maxsize=4096)
    def contextual_mentions(self,text):
        sentence = canonical(text)
        mentioned = {v[0] for v in self.mentions(text)}
        domain = tuple(bool(p.search(sentence)) for p in VENUE_REFERENCES)
        return mentioned, domain, bool(OFFER.search(text))

    def features(self,prefix):
        names, base = super().features(prefix)
        latest = prefix[-1][0]
        seen = defaultdict(list)
        for i,(stamp,user,text) in enumerate(prefix):
            mentions, domain, offer = self.contextual_mentions(text)
            reply = prefix[i+1] if i+1<len(prefix) else None
            response = reply[2] if reply and reply[1] and not user else ''
            flags = bool(CONFIRM.search(response)),bool(DECLINE.search(response))
            for name in mentions:
                seen[name].append((stamp,user,domain,offer,flags))
        added = []
        for name in names:
            rows = seen[name]
            follow = [r for r in rows if r[4][0] or r[4][1]]
            most = follow[-1] if follow else None
            accepted = most is not None and most[4][0] and not most[4][1]
            rejected = most is not None and most[4][1]
            venue = [log1p(self.venue_counts[i].get(name,0)) for i in range(3)]
            typed = [max((1./(1+latest-r[0]) for r in rows if r[2][i]),default=0.) for i in range(3)]
            promoted = [max((1./(1+latest-r[0]) for r in rows if r[2][i] and r[3]),default=0.) for i in range(3)]
            speaker = [max((1./(1+latest-r[0]) for r in rows if r[1] == side),default=0.) for side in (True,False)]
            added.append([*venue,*typed,*promoted,*speaker,accepted,rejected,
                          1./(1+latest-most[0]) if most else 0.])
        return names,np.column_stack((base,np.asarray(added)))


def fit(extractor, dialogues, eligible):
    rng = np.random.default_rng(39204)
    features,labels = [[],[],[]],[[],[],[]]
    for dialogue in dialogues:
        for turn in dialogue['turns']:
            stamp = int(turn['turn_id'])
            if stamp not in eligible[dialogue['dialogue_id']]:
                continue
            names,matrix = extractor.features(visible_prefix(dialogue,stamp))
            reference = release_values(turn)
            for slot in range(3):
                positives = np.asarray([v in reference[slot] for v in names])
                bad = np.flatnonzero(~positives)
                recent = bad[np.argsort(matrix[bad,1],kind='stable')[:24]]
                typed = bad[np.argsort(-matrix[bad,30+slot],kind='stable')[:12]]
                sample = rng.choice(bad,min(len(bad),36),replace=False)
                use = np.unique(np.r_[recent,typed,sample,np.flatnonzero(positives),0])
                features[slot].extend(matrix[use])
                labels[slot].extend(positives[use])
    models = tuple(HistGradientBoostingClassifier(max_iter=115,max_leaf_nodes=18,min_samples_leaf=30,
                                                 learning_rate=.07,l2_regularization=2.,early_stopping=False,
                                                 random_state=39204).fit(x,y)
                   for x,y in zip(features,labels,strict=True))
    return models,{'rows':[len(y) for y in labels],'positives':[int(sum(y)) for y in labels]}


def score(extractor, models, prefix, depth=5):
    names, view = extractor.features(prefix)
    groups = []
    for model in models:
        p = model.predict_proba(view)[:,1]
        ranks = np.argsort(-p,kind='stable')[:depth]
        groups.append(tuple(Endpoint(names[i],float(p[i])) for i in ranks))
    return tuple(groups)
