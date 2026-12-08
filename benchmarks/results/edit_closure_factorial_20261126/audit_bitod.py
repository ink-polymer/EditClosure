"""Audit BiToD's native English test records for delayed categorical reads."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
import re

from benchmarks.results.edit_closure_paper_matrix_20261125.audit_public_alternatives import fingerprint, overlap, read, references
from benchmarks.results.edit_closure_public_source_extension_20261126.audit import spoken_pool
from experiments.io import atomic_json, sha


RELEASE = 'https://raw.githubusercontent.com/HLTCHKUST/BiToD/main/'
TEST_SHA = '5d6cc59332d965d1762ac181dbaa9a1938b3f4dcd3d3ba5ff4bf5fdb1ac115e0'
PARAM = re.compile(r'api\.([a-z_]+)\((.*)\)', re.DOTALL)


def run(args):
    data = read(args.test)
    if sha(args.test) != TEST_SHA or len(data) != 442:
        raise ValueError('Expected the pinned BiToD English test file')
    apis = {e['active_intent'] for r in data.values() for e in r['Events'] if e['Agent'] == 'User'} - {'chat'}
    schemas = {api: args.apis/(api+'.json') for api in sorted(apis)}
    categories = {api: {s['Name']: {str(v).casefold() for v in s['Categories']}
                        for s in read(path)['input'] if s['Type'] == 'Categorical' and s.get('Categories')}
                  for api, path in schemas.items()}
    sgd_dimensions = {s['service_name']: prod(len(p['possible_values'])+2 for p in s['slots'] if p['is_categorical'])
                      for split in ('train', 'dev', 'test') for s in read(args.sgd/split/'schema.json')}
    prior = references(args.crosswoz, args.multiwoz, args.sgd)
    prior['spokenwoz'] = spoken_pool(args)
    origins, shortlist = [], []
    counts, services, relations = Counter(), defaultdict(Counter), Counter()
    for identity, record in sorted(data.items()):
        if identity != record['Dialogue_id']:
            raise ValueError('The release key differs from the dialogue origin')
        events = record['Events']
        transcript = fingerprint(e['Text'] for e in events if e.get('Text'))
        origins.append((identity, transcript))
        used = {e['active_intent'] for e in events if e['Agent'] == 'User'} - {'chat'}
        multi = len({api.removesuffix('_search').removesuffix('_booking') for api in used}) >= 2
        counts['multi_domain_dialogues'] += multi
        counts['multi_api_dialogues'] += len(used) >= 2
        history, pending = defaultdict(dict), defaultdict(dict)
        seen = set()
        for t, event in enumerate(events):
            agent = event['Agent']
            if agent == 'Wizard' and 'API' in event:
                api = event['API']
                if event['Actions'] != 'query' or api not in seen:
                    raise ValueError(f'Historical request without an earlier state in {identity}/{t}')
                counts['logged_requests'] += 1
                for arg in event['Constraints']:
                    for name, expr in arg.items():
                        relation, value = PARAM.fullmatch(expr).groups()
                        relations[relation] += 1
                        if name in categories[api]:
                            pending[api][name] = (t, relation == 'equal_to' and value.casefold() in categories[api][name])
            if agent != 'User' or event['active_intent'] == 'chat':
                continue
            counts['service_user_states'] += 1
            api = event['active_intent']
            seen.add(api)
            history[api].update(pending.pop(api, {}))
            if not multi or len(history[api]) < 2:
                continue
            counts['multi_domain_states_with_two_categorical_addresses'] += 1
            services[api]['addressable_frames'] += 1
            state = event['state'][api]
            state_exact = all(p['relation'] == 'equal_to' and len(p['value']) == 1
                              and str(p['value'][0]).casefold() in categories[api][name]
                              for name, p in state.items() if name in categories[api])
            if not state_exact or not all(valid for _, valid in history[api].values()):
                continue
            fields = sorted((name, at) for name, (at, _) in history[api].items())
            if any(at >= t for _, at in fields):
                raise ValueError('A proposed read precedes neither its label nor the requested turn')
            services[api]['equality_compatible_frames'] += 1
            shortlist.append({'dialogue': identity, 'event': t, 'api': api, 'addresses': fields})

    repeats = overlap(origins, prior)
    audit = {'source': sha(__file__), 'release': {'url': RELEASE+'data/en_test.json', 'sha256': TEST_SHA},
             'api_files': {api: {'sha256': sha(path), 'url': RELEASE+'knowledgebase/apis/'+path.name}
                           for api, path in schemas.items()},
             'dialogues': len(data), 'counts': counts, 'request_relations': relations, 'prior_overlap': repeats,
             'schema': {api: {'categorical_cardinalities': {name: len(v) for name, v in vals.items()},
                              'state_count_with_none_and_any': prod(len(v)+2 for v in vals.values()), **services[api]}
                        for api, vals in categories.items()},
             'largest_original_sgd_state_count': max(sgd_dimensions.values()), 'equality_subset': shortlist,
             'formal_groups_locked': 0, 'model_scored': False}
    atomic_json(args.output, audit)
    print(len(data), dict(counts), dict(relations), len(shortlist), 'equality-compatible candidates in',
          len({r['dialogue'] for r in shortlist}), 'dialogues', repeats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('test', 'apis', 'crosswoz', 'multiwoz', 'sgd', 'spoken-train-dev', 'spoken-test', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
