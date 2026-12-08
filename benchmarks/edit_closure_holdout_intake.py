"""Build blind rosters for the five frozen EditClosure dialogue cohorts."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize
from zipfile import ZipFile

from experiments.io import atomic_json, sha
from . import edit_closure_public_lineage as public_lineage
from .benchmark_edit_closure_sgd_roster_audit import addresses
from .edit_closure_copy_challenge import ARCHIVE_SHA
from .edit_closure_crosswoz import ARCHIVES, public_frames, to_dialogue
from .edit_closure_dialogue import read_split
from .edit_closure_source_cohort import past_taxi_prefixes
from .results.edit_closure_paper_matrix_20261125.audit_public_alternatives import WORDS, fingerprint, references
from .results.edit_closure_public_source_extension_20261126.audit import identity, source_menu, spoken_pool


GROUPS = {
    'crosswoz_test': 'crosswoz_en', 'dstc9_public': 'dstc9_en', 'metadata_taxi': 'crosswoz_en',
    'official': 'sgd', 'unused_multi_service': 'sgd',
}
SGD_GROUP_SPLITS = {'official': 'test', 'unused_multi_service': 'train'}
ALIASES = {'crosswoz': 'crosswoz_en', 'crosswoz_en_unused': 'crosswoz_en', 'alias_dev': 'crosswoz_en',
           'brucenju/crosswoz_sft': 'crosswoz_en',
           'gem_crosswoz': 'crosswoz_en', 'gem_crosswoz_cmt': 'crosswoz_en',
           'crosswoz_en/human_val': 'crosswoz_en', 'crosswoz_en/human_val_data': 'crosswoz_en',
           'dstc9': 'dstc9_en', 'dstc9_zh': 'dstc9_en', 'multiwoz': 'multiwoz22',
           'multiwoz21': 'multiwoz22', 'multiwoz23': 'multiwoz22', 'multiwoz24': 'multiwoz22',
           'stanford_oval/multiwoz_acl2022': 'multiwoz22', 'multiwoz_acl2022': 'multiwoz22',
           'sgd_x': 'sgd', 'ketod': 'sgd', 'multi3woz': 'multiwoz22',
           'anytod/sgd': 'sgd', 'anytod_sgd': 'sgd',
           'gem_sgd': 'sgd', 'gem_schema_guided_dialog': 'sgd', 'mediform/sgd_sharegpt': 'sgd',
           'mediform/sgd_sharegpt/only_function': 'sgd', 'mediform/sgd_sharegpt/function_cot': 'sgd',
           'mediform/sgd_sharegpt/function_cot_nlg': 'sgd',
           'emowoz_2.0': 'multiwoz22', 'emowoz_2_0': 'multiwoz22',
           'multiuser_multiwoz': 'multiwoz22', 'multi_user_multiwoz': 'multiwoz22',
           'coprus': 'multiwoz22', 'coprus_data': 'multiwoz22', 'coprus_multiwoz': 'multiwoz22',
           'fusedchat': 'multiwoz22', 'fused_chat': 'multiwoz22', 'tomyoung903/fusedchat': 'multiwoz22',
           'toolwoz': 'multiwoz22', 'dstc8_multiwoz2.0': 'multiwoz22',
           'titan': 'multiwoz22', 'styan26/titan_evaluation_master': 'multiwoz22',
           'styanxdu/titan_evaluation_master': 'multiwoz22',
           'dstc8_multiwoz2_0': 'multiwoz22', 'metalwoz_multiwoz2.0': 'multiwoz22',
           'metalwoz_multiwoz2_0': 'multiwoz22', 'rdfdial/multiwoz_rdf': 'multiwoz22',
           'codial/datasets/multiwoz_2.2': 'multiwoz22', 'sgp_tod/schema/multiwoz': 'multiwoz22',
           'sgp_tod/schema/star': 'star',
           'orange/rdfdial/multiwoz_rdf': 'multiwoz22', 'starv2': 'star', 'star_v2': 'star',
           'bitod_en': 'bitod', 'bitod_english': 'bitod', 'bitod_english_train': 'bitod',
           'bitod_english_valid': 'bitod', 'hltchkust/bitod': 'bitod',
           'emowoz_dialmage': 'dialmage', 'convlab_dialmage': 'dialmage', 'convlab/dialmage': 'dialmage'}
MULTIWOZ_VERSIONS = re.compile(r'multiwoz[ _]*v?(?:1[ ._]*0|2[ ._]*[0-4]|3[ ._]*0)')
PICPERSONA_NAMES = {'picpersona', 'picpersona_tod'}
PICPERSONA_SGD = re.compile(r'([0-9]+_[0-9]+)_(train|dev|test)')
AUTOTOD_NAMES = {'autotod', 'auto_tod', 'dadamrx/autotod'}
AUTOTOD_SGD = re.compile(r'(?:train|dev|test)_([0-9]+_[0-9]+)')
PARLAI_SGD_NAMES = {'google_sgd_simulation_splits', 'parlai_google_sgd_simulation_splits',
                    'facebookresearch/parlai/google_sgd_simulation_splits'}
PARLAI_SGD_ID = re.compile(r'([0-9]+_[0-9]+)_from_(?:train|dev|test)_[0-9]{3}')
CONVLAB_SGD_RELEASE = re.compile(r'(?:convlab[/_])?(sgd[1-5]?)')
CONVLAB_SGD_ID = re.compile(r'(sgd[1-5]?)-(train|validation|test)-(0|[1-9][0-9]{0,4})')
GEM_SGD_NAMES = {'gem_sgd', 'gem_schema_guided_dialog', 'gem/schema_guided_dialog',
                 'gem/gem/schema_guided_dialog', 'bentrevett/schema_guided_dialog'}
GEM_SGD_ID = re.compile(r'schema_guided_dialog-([a-z0-9_]+)-(0|[1-9][0-9]{0,5})')
NLSI_NAMES = {'nlsi', 'nikitam/nlsi', 'nikitacs16/nlsi'}
MTU_EVAL_NAMES = {'mtu_eval', 'mtu_bench', 'wpei/mtu_bench', 'mtu_bench_team/mtu_bench'}
OVERRIDE_NAMES = {'override', 'override_gold', 'eneserman/override', 'enes123erman/override_dataset'}
PYTOD_NAMES = {'pytod', 'apple/ml_pytod', 'apple_aiml_research/ml_pytod'}
PYTOD_CORRECTION_IDS = {'11_0122': '11_00122', '14_000126': '14_00126'}
MULTIWOZ_ID = re.compile(r'(?:sng|ssng|mul|pmul|woz)[0-9]+')
DSTC11_NAMES = {'dstc11', 'dstc11_track3', 'dstc11_track_3', 'dstc11_speech_aware', 'speech_aware_multiwoz'}
ACCENTOR_NAMES = {'accentor', 'facebookresearch/accentor'}
ACCENTOR_SGD_ID = re.compile(r'(?:train|dev|test)?([0-9]+_[0-9]+)')
COD_NAMES = {'cod', 'cambridgeltl/cod'}
COD_PARTITION = re.compile(r'(?:cod|cambridgeltl/cod)/(?:ar|en|id|ru|sw)_(?:dev|test)(?:\.json)?')
COD_SGD_ID = re.compile(r'[0-9]+_[0-9]{5}')
NEURALWOZ_NAMES = {'neuralwoz', 'naver_ai/neuralwoz', 'nwoz_taxi_0'}
OUT_OF_SCHEMA_SOURCES = {'d_sgd': ('D-SGD', 'sgd'), 'd_multiwoz': ('D-MultiWoz', 'multiwoz22')}
DIALFORK_NAMES = {'dialfork', 'dialfork/dialfork', 'idiap/dialfork'}
DIALFORK_ID = re.compile(r'([0-9]+)(?:-(?:conformant|(?:wic|sspc|gr|csc)-k[1-4]))?')
NCUSER_NAMES = {'ncuser', 'ncuser_multiwoz', 'holi_lab/ncuser'}
NCUSER_TRIAL = re.compile(r'((?:sng|ssng|mul|pmul|woz)[0-9]+)\.json_[0-9]+')
CSP_CROSSWOZ_NAMES = {'csp_dst_crosswoz_en', 'csp_dst/crosswoz_en', 'stanford_oval/csp_dst/crosswoz_en'}
CSP_CROSSWOZ_TURN = re.compile(r'([0-9]+)(?:/[0-9]+)?')
FRAMELY_TEST_EXPORTS = {'framely/crosswoz/processed_test', 'framely/crosswoz/processed_test.json'}
CONFETTI_NAMES = {'confetti', 'amazon_science/confetti', 'confetti/conversationsclean', 'confetti/dialogacts'}
CONFETTI_DIALOGUE = re.compile(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})(?:_[0-9]+)?')
SPOKENTOD_NAMES = {'spokentod', 'holi_lab/spokentod', 'spokenus', 'holi_lab/spokenus'}
DIALOGIC_NAMES = {'dialogic', 'leezekun/dialogic', 'dialogic_simulated_dialogues'}
DIALOGIC_COMBINED_ID = re.compile(r'comb_([a-z0-9]+)_([a-z0-9]+)')
PRIOR_DIGESTS = {
    'crosswoz_en': '345d14ab2df766b0aa45e43c60f5857158c69e6eeb5e9a913b94fb9d29d7bed0',
    'dstc9_en': 'cd80d530da1ccbe20ad054d62808a756b86128b5afc602196d01e1f58bacf1fc',
    'multiwoz22': '7e1c0f0460e822c1de8986233d5e039447b85146ab1387513d0e3a64e92c8880',
    'sgd': 'd093ec32ee83697c863abbfb1fbdc6147abb137a2bcc2419f8c3744560210386',
    'spokenwoz': '6adf11763f7881326981ea144271bae9fb9e9cac4392f094bbd1fa2239b14e04',
}
SGD_SCHEMA_DIGESTS = {
    'train': '97b6c21673aa7e5c2d1ceef52aa35170c565223cdcbf33bb24c69739bda04a82',
    'dev': '8fee8b1211500a4a1fb071765150e3267d20148bcad72a22c04bb1fdcd649366',
    'test': '0b4af32e01695aec4788681fe6b22fb7ee908907269f5ac7167d01f4c4132bcb',
}
SGD_ARCHIVE_RECEIPT = Path(__file__).parent/'results/edit_closure_blind_intake_20261126/sgd-release-coverage-20261130.json'
SGD_ARCHIVE_SHA = '8fdcca592361c353c1b2a4370d7cd67d33ba9bc56c23c352d0b6f8fed7a0f0c0'


def read(path):
    return json.loads(path.read_bytes())


def origin(namespace, key):
    namespace = re.sub(r'[\s_-]+', '_', namespace.casefold().strip())
    if MULTIWOZ_VERSIONS.fullmatch(namespace):
        namespace = 'multiwoz22'
    key = identity(key)
    if namespace in PICPERSONA_NAMES:
        if match := PICPERSONA_SGD.fullmatch(key):
            return 'sgd', match[1]
    if namespace in AUTOTOD_NAMES:
        if match := AUTOTOD_SGD.fullmatch(key):
            return 'sgd', match[1]
    if namespace in PARLAI_SGD_NAMES and (match := PARLAI_SGD_ID.fullmatch(key)):
        return 'sgd', match[1]
    if release := CONVLAB_SGD_RELEASE.fullmatch(namespace):
        if (match := CONVLAB_SGD_ID.fullmatch(key)) and release[1] in ('sgd', match[1]):
            split = 'dev' if match[2] == 'validation' else match[2]
            originals = public_lineage.read_convlab_sgd_ids()[split]
            position = int(match[3])
            if position < len(originals):
                return 'sgd', originals[position]
        if COD_SGD_ID.fullmatch(key):
            return 'sgd', key
    if namespace in GEM_SGD_NAMES:
        if match := GEM_SGD_ID.fullmatch(key):
            originals = public_lineage.read_gem_sgd_ids().get(match[1], ())
            position = int(match[2])
            if position < len(originals):
                return 'sgd', originals[position]
        return 'sgd', key
    if namespace in NLSI_NAMES and (parent := public_lineage.read_nlsi_ids().get(key)):
        return 'sgd', parent
    if namespace in MTU_EVAL_NAMES and (parent := public_lineage.read_mtu_eval_origins().get(key)):
        return parent[0], identity(parent[1])
    if (namespace in OVERRIDE_NAMES or namespace == 'sgd' and key.startswith(('sgd-', 'sgd_'))) and (
            parent := public_lineage.read_override().get(key)):
        return 'sgd', parent[0]
    if namespace in PICPERSONA_NAMES or namespace in AUTOTOD_NAMES:
        if MULTIWOZ_ID.fullmatch(key):
            return 'multiwoz22', key
    if namespace in DSTC11_NAMES and MULTIWOZ_ID.fullmatch(key):
        return 'multiwoz22', key
    if namespace in PYTOD_NAMES:
        return 'sgd', PYTOD_CORRECTION_IDS.get(key, key)
    if namespace in ACCENTOR_NAMES | {'accentor_sgd'} and (match := ACCENTOR_SGD_ID.fullmatch(key)):
        return 'sgd', match[1]
    if namespace in ACCENTOR_NAMES | {'accentor_multiwoz', 'accentor_multiwoz_1k'} and MULTIWOZ_ID.fullmatch(key):
        return 'multiwoz22', key
    if (namespace in COD_NAMES or COD_PARTITION.fullmatch(namespace)) and COD_SGD_ID.fullmatch(key):
        return 'sgd', key
    if namespace in NEURALWOZ_NAMES and MULTIWOZ_ID.fullmatch(key):
        return 'multiwoz22', key
    if namespace in OUT_OF_SCHEMA_SOURCES:
        release, parent = OUT_OF_SCHEMA_SOURCES[namespace]
        item = public_lineage.read_out_of_schema()[release].get(key)
        return parent, item[0] if item is not None else key
    if namespace in DIALFORK_NAMES and (match := DIALFORK_ID.fullmatch(key)):
        return 'dialfork', match[1]
    if namespace in NCUSER_NAMES:
        if match := NCUSER_TRIAL.fullmatch(key):
            return 'multiwoz22', match[1]
        if MULTIWOZ_ID.fullmatch(key):
            return 'multiwoz22', key
    if namespace in CSP_CROSSWOZ_NAMES:
        if match := CSP_CROSSWOZ_TURN.fullmatch(key):
            return 'crosswoz_en', match[1]
    if namespace in FRAMELY_TEST_EXPORTS and key in public_lineage.read_framely_crosswoz_ids():
        return 'crosswoz_en', key
    if namespace in CONFETTI_NAMES and (match := CONFETTI_DIALOGUE.fullmatch(key)):
        return 'confetti', match[1]
    if namespace in SPOKENTOD_NAMES and key.startswith('emowoz_'):
        parent = key.removeprefix('emowoz_')
        if MULTIWOZ_ID.fullmatch(parent):
            return 'multiwoz22', parent
    if namespace in DIALOGIC_NAMES and (match := DIALOGIC_COMBINED_ID.fullmatch(key)):
        if all(MULTIWOZ_ID.fullmatch(parent) for parent in match.groups()):
            return 'multiwoz22', match[1]
    if namespace == 'toolwoz':
        key = key.removeprefix('sim_')
    if namespace in ('smwoz', 'smwoz/smwoz'):
        if parent := public_lineage.smwoz_parent(key):
            return 'multiwoz22', parent
    return ALIASES.get(namespace, namespace), key


def read_english(path, member):
    if member is None:
        return read(path)
    with ZipFile(path) as bundle:
        return json.loads(bundle.read(member))


def normalized_turn(utterance):
    return ' '.join(WORDS.findall(normalize('NFKC', utterance).casefold()))


def turn_fingerprint(utterance):
    turn = normalized_turn(utterance)
    return sha256(turn.encode()).hexdigest() if turn else None


def prefix_fingerprints(utterances):
    """Use the full-transcript normalization at each causal boundary."""
    digest = sha256()
    seen = False
    for utterance in utterances:
        turn = normalized_turn(utterance)
        if turn:
            if seen:
                digest.update(b'\0')
            digest.update(turn.encode())
            seen = True
        yield digest.hexdigest()


def embedded_transcripts(utterances, known):
    """Find complete known conversations after a leading turn was inserted."""
    turns = [turn.encode() for text in utterances if (turn := normalized_turn(text))]
    matched = set()
    for start in range(1, len(turns)):
        digest = sha256()
        for position in range(start, len(turns)):
            if position > start:
                digest.update(b'\0')
            digest.update(turns[position])
            if (value := digest.hexdigest()) in known:
                matched.add(value)
    return matched


def english(path, member, group, *, prefixes=None, turn_texts=None):
    raw = read_english(path, member)
    source, frames = {}, {}
    for key, obj in raw.items():
        if any('user_state' not in m for m in obj['messages'] if m['role'] == 'usr'):
            raise ValueError(f'Missing original user-state annotation in {key}')
        dialogue, acts = to_dialogue(key, obj)
        if group == 'metadata_taxi':
            _, eligible = past_taxi_prefixes(dialogue, acts, obj['messages'])
        else:
            eligible = set(public_frames(dialogue, acts))
        items = []
        menu = source_menu(dialogue, acts)
        for t in sorted(eligible):
            turn = dialogue['turns'][t]
            _, legal = menu[t]
            if len(legal) < 2 or any(q[1] >= t for q in legal):
                raise ValueError(f'Invalid original reading window in {key}/{t}')
            frame, = turn['frames']
            items.append({'turn': t, 'addresses': sorted(legal), 'copy_labels': len(frame['slots'])})
        utterances = tuple(m['content'] for m in obj['messages'])
        if turn_texts is not None and items:
            turn_texts[key] = utterances
        if prefixes is not None and items:
            all_prefixes = tuple(prefix_fingerprints(utterances))
            source[key] = all_prefixes[-1]
            prefixes[key] = set(all_prefixes), {all_prefixes[f['turn']] for f in items}
        else:
            source[key] = fingerprint(utterances)
        frames[key] = items
    return source, frames, {str(path): sha(path)}


def original_sgd_schemas(root):
    schemas = {}
    for split, digest in SGD_SCHEMA_DIGESTS.items():
        data = (root/split/'schema.json').read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'Original SGD {split} schema has changed')
        schemas[split] = {entry['service_name']: entry for entry in json.loads(data)}
    return schemas


def original_sgd_services(root):
    return {name: entry for schema in original_sgd_schemas(root).values() for name, entry in schema.items()}


def sgd(directory, original_services, *, prefixes=None, turn_texts=None):
    schema_path = directory/'schema.json'
    services = set()
    for entry in read(schema_path):
        name = entry['service_name']
        if name in services:
            raise ValueError(f'Duplicate SGD service definition: {name}')
        if original_services.get(name) != entry:
            raise ValueError(f'SGD service definition differs from the original release: {name}')
        services.add(name)
    categorical = {name: {s['name']: {value.casefold() for value in s['possible_values']}
                         for s in original_services[name]['slots'] if s['is_categorical']} for name in services}
    api_arguments = {name: {intent['name']: set(intent['required_slots']) | intent['optional_slots'].keys()
                            for intent in original_services[name]['intents']} for name in services}
    paths = sorted(directory.glob('dialogues_*.json'))
    by_id, positions, transcripts = {}, {}, {}
    for path in paths:
        for obj in read(path):
            key = obj['dialogue_id']
            if key in by_id:
                raise ValueError(f'Duplicate native dialogue ID {key}')
            names = set(obj['services'])
            if len(names) != len(obj['services']) or not names <= services:
                raise ValueError(f'Invalid declared SGD services in {key}')
            user_services, user_positions = set(), defaultdict(list)
            for at, turn in enumerate(obj['turns']):
                speaker = turn['speaker']
                if speaker not in ('USER', 'SYSTEM'):
                    raise ValueError(f'Unknown SGD speaker in {key}/{at}')
                frame_services = [frame['service'] for frame in turn['frames']]
                if len(frame_services) != len(set(frame_services)):
                    raise ValueError(f'Duplicate SGD service frame in {key}/{at}')
                if not set(frame_services) <= names:
                    raise ValueError(f'Undeclared SGD frame service in {key}')
                if speaker == 'USER':
                    user_services.update(frame_services)
                    if prefixes is not None and len(names) > 1:
                        for service in frame_services:
                            user_positions[service].append(at)
                if len(names) > 1:
                    for frame in turn['frames']:
                        if 'service_call' not in frame:
                            continue
                        call = frame['service_call']
                        if speaker != 'SYSTEM' or not isinstance(call, dict) or not isinstance(call.get('parameters'), dict):
                            raise ValueError(f'Invalid SGD system request in {key}/{at}/{frame["service"]}')
                        service, method, parameters = frame['service'], call.get('method'), call['parameters']
                        allowed = api_arguments[service]
                        if not isinstance(method, str) or method not in allowed:
                            raise ValueError(f'Unknown SGD request method in {key}/{at}/{service}: {method!r}')
                        # The original release includes partial calls, so validate the supplied arguments.
                        if unexpected := parameters.keys() - allowed[method]:
                            raise ValueError(f'Parameters outside SGD method {method} in '
                                             f'{key}/{at}/{service}: {sorted(unexpected)}')
                        domain = categorical[service]
                        for slot, value in parameters.items():
                            if not isinstance(value, str):
                                raise ValueError(f'Nonstring SGD request value in {key}/{at}/{service}/{slot}')
                            if slot in domain and value.casefold() not in domain[slot]:
                                raise ValueError(f'SGD request value outside the original alphabet in {key}/{at}/{slot}')
            if len(names) > 1 and user_services != names:
                raise ValueError(f'Missing SGD user-service trajectory in {key}')
            utterances = tuple(t['utterance'] for t in obj['turns'])
            if turn_texts is not None and len(names) > 1:
                turn_texts[key] = utterances
            if user_positions:
                hashes = tuple(prefix_fingerprints(utterances))
                by_id[key], positions[key], transcripts[key] = hashes[-1], user_positions, hashes
            else:
                by_id[key] = fingerprint(utterances)
    dialogues, _, _ = read_split(directory, multi=True)
    frames = {key: [] for key in by_id}
    for (key, service, t), fields in sorted(addresses(dialogues).items()):
        if any(stamp > t for _, stamp in fields):
            raise ValueError(f'Future request in {key}/{service}/{t}')
        frames[key].append({'service': service, 'turn': t, 'addresses': fields})
    for key, hashes in transcripts.items():
        if frames[key]:
            prefixes[key] = set(hashes), {hashes[positions[key][f['service']][f['turn']]] for f in frames[key]}
    return by_id, frames, {str(path): sha(path) for path in [schema_path, *paths]}


def prior_index(args):
    raw = references(args.crosswoz, args.multiwoz, args.sgd)
    raw['spokenwoz'] = spoken_pool(args)
    with ZipFile(args.multiwoz21) as bundle:
        mw21 = json.loads(bundle.read('MultiWOZ_2.1/data.json'))
    u, ids, text = raw['multiwoz22']
    raw['multiwoz22'] = (u, ids | {identity(k) for k in mw21},
                        text | {fingerprint(t['text'] for t in r['log']) for r in mw21.values()})
    return raw


def verify_prior_index(prior):
    fingerprints = {name: sha256(json.dumps([count, sorted(ids), sorted(text)],
                                            separators=(',', ':')).encode()).hexdigest()
                    for name, (count, ids, text) in prior.items()}
    changed = set(fingerprints) ^ set(PRIOR_DIGESTS)
    changed.update(name for name in fingerprints.keys() & PRIOR_DIGESTS.keys()
                   if fingerprints[name] != PRIOR_DIGESTS[name])
    if changed:
        raise ValueError(f'Previous corpus index is incomplete or changed: {sorted(changed)}')
    return fingerprints


def reference_index_digests():
    return {'prior_index_digests': PRIOR_DIGESTS, 'sgd_original_schema_digests': SGD_SCHEMA_DIGESTS,
            'sgd_scored_reference_receipt_sha256': SGD_ARCHIVE_SHA,
            'derived_transcript_index_sha256': public_lineage.INDEX_SHA,
            'cod_transcript_index_sha256': public_lineage.COD_INDEX_SHA,
            'titan_transcript_index_sha256': public_lineage.TITAN_INDEX_SHA,
            'spokentod_transcript_index_sha256': public_lineage.SPOKENTOD_INDEX_SHA,
            'dialogic_transcript_index_sha256': public_lineage.DIALOGIC_INDEX_SHA,
            'sgd_template_transcript_index_sha256': public_lineage.SGD_TEMPLATE_INDEX_SHA,
            'tft_transcript_index_sha256': public_lineage.TFT_INDEX_SHA,
            'neuralwoz_transcript_index_sha256': public_lineage.NEURALWOZ_INDEX_SHA,
            'out_of_schema_transcript_index_sha256': public_lineage.OUT_OF_SCHEMA_INDEX_SHA,
            'convlab_sgd_original_id_index_sha256': public_lineage.CONVLAB_SGD_INDEX_SHA,
            'gem_sgd_original_id_index_sha256': public_lineage.GEM_SGD_INDEX_SHA,
            'nlsi_sgd_source_audit_sha256': public_lineage.NLSI_AUDIT_SHA,
            'mtu_eval_lineage_audit_sha256': public_lineage.MTU_EVAL_AUDIT_SHA,
            'override_sgd_gold_lineage_sha256': public_lineage.OVERRIDE_INDEX_SHA,
            'override_single_turn_fingerprints_sha256': public_lineage.OVERRIDE_SINGLE_TURNS_SHA,
            'historical_dialogue_variant_index_sha256': public_lineage.HISTORICAL_DIALOGUE_INDEX_SHA,
            'dstc11_multiwoz_lineage_sha256': public_lineage.DSTC11_INDEX_SHA,
            'framely_crosswoz_lineage_sha256': public_lineage.FRAMELY_CROSSWOZ_AUDIT_SHA,
            'reviewed_bitod_index_sha256': public_lineage.BITOD_INDEX_SHA,
            'reviewed_bitod_words_sha256': public_lineage.BITOD_WORDS_SHA}


def prior_utterances(args):
    for part, stamp in {**ARCHIVES, 'dstc9-250': ARCHIVE_SHA}.items():
        path = args.crosswoz/f'{part}.json.zip'
        if sha(path) != stamp:
            raise ValueError(f'Unexpected revision for {part}')
        for row in read_english(path, f'{part}.json').values():
            yield tuple(t['content'] for t in row['messages'])
    for root in (args.multiwoz, args.sgd):
        for file in sorted(root.glob('*/dialogues_*.json')):
            for row in read(file):
                yield tuple(t['utterance'] for t in row['turns'])
    with ZipFile(args.multiwoz21) as bundle:
        for row in json.loads(bundle.read('MultiWOZ_2.1/data.json')).values():
            yield tuple(t['text'] for t in row['log'])
    for path in (args.spoken_train_dev, args.spoken_test):
        for row in read(path).values():
            yield tuple(t['text'] for t in row['log'])


def prior_prefix_matches(args, pending):
    """Find a proposed scoring prefix at any turn boundary in earlier transcripts."""
    if not pending:
        return set()
    matches = set()
    for utterances in prior_utterances(args):
        matches.update(pending.intersection(prefix_fingerprints(utterances)))
        if matches != pending:
            matches.update(embedded_transcripts(utterances, pending))
    return matches


def scored_word_prefixes(rows):
    """Index candidate scoring prefixes using exact words without turn boundaries."""
    index = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for row in rows:
        utterances = row.get('turn_text', ())
        scored = row.get('prefixes', ((), ()))[1]
        words = []
        for text, digest in zip(utterances, prefix_fingerprints(utterances), strict=True):
            words.extend(normalized_turn(text).split())
            if words and digest in scored:
                index[words[0]][len(words)][tuple(words)].add(row['text_sha256'])
    return index


def transcript_words(utterances):
    return tuple(word for text in utterances for word in normalized_turn(text).split())


def word_prefix_hits(words, index):
    found = set()
    for start, word in enumerate(words):
        for width, prefixes in index.get(word, {}).items():
            if start+width <= len(words):
                found.update(prefixes.get(words[start:start+width], ()))
    return found


def word_stream_targets(rows):
    targets = defaultdict(list)
    for key, words in rows:
        stream = ' ' + ' '.join(words) + ' '
        for word in set(words):
            targets[word].append((key, stream))
    return targets


def contained_word_hits(words, targets):
    if not words:
        return set()
    stream = ' ' + ' '.join(words) + ' '
    return {key for key, text in targets.get(words[0], ()) if stream in text}


def prior_word_matches(args, index, candidates):
    """Check reused scoring text and embedded full transcripts after resegmentation."""
    targets = word_stream_targets((row['text_sha256'], transcript_words(row['turn_text'])) for row in candidates)
    prefix_hits, transcript_hits = set(), set()
    for utterances in prior_utterances(args):
        words = transcript_words(utterances)
        if words:
            prefix_hits.update(word_prefix_hits(words, index))
            transcript_hits.update(contained_word_hits(words, targets))
    return prefix_hits, transcript_hits


def prior_scored_utterances(args, original_schemas):
    """Yield original public and past-taxi prefixes, and multi-service SGD prefixes."""
    for part, stamp in {**ARCHIVES, 'dstc9-250': ARCHIVE_SHA}.items():
        path = args.crosswoz/f'{part}.json.zip'
        if sha(path) != stamp:
            raise ValueError(f'Unexpected revision for {part}')
        for key, record in read_english(path, f'{part}.json').items():
            messages = record['messages']
            dialogue, acts = to_dialogue(key, record)
            ends = set(public_frames(dialogue, acts))
            if part != 'dstc9-250':
                ends.update(past_taxi_prefixes(dialogue, acts, messages)[1])
            utterances = tuple(t['content'] for t in messages)
            for at in sorted(ends):
                yield utterances[:at+1]
    receipt = SGD_ARCHIVE_RECEIPT.read_bytes()
    if sha256(receipt).hexdigest() != SGD_ARCHIVE_SHA:
        raise ValueError('The archived SGD scored-reference receipt has changed')
    original_files = json.loads(receipt)['data_files']
    for split, schema in original_schemas.items():
        prefixes, texts = {}, {}
        _, _, files = sgd(args.sgd/split, schema, prefixes=prefixes, turn_texts=texts)
        if {Path(p).name: digest for p, digest in files.items()} != original_files[split]:
            raise ValueError(f'The original scored SGD {split} files differ from their archived contents')
        for key, (_, scored) in prefixes.items():
            utterances = texts[key]
            for at, digest in enumerate(prefix_fingerprints(utterances)):
                if digest in scored:
                    yield utterances[:at+1]


def contains_prior_scored_words(candidates, original_prefixes):
    """Find an old scoring span wholly inside a new scored context."""
    targets = defaultdict(list)
    for row in candidates:
        utterances = row['turn_text']
        ends = [at for at, digest in enumerate(prefix_fingerprints(utterances)) if digest in row['prefixes'][1]]
        if ends:
            words = transcript_words(utterances[:ends[-1]+1])
            stream = ' '+' '.join(words)+' '
            for word in set(words):
                targets[word].append((row['text_sha256'], stream))
    if not targets:
        return set()
    hits = set()
    for utterances in original_prefixes:
        words = transcript_words(utterances)
        if words and words[0] in targets:
            stream = ' '+' '.join(words)+' '
            hits.update(key for key, text in targets[words[0]] if key not in hits and stream in text)
    return hits


def reviewed_word_overlaps(index, candidates, reference):
    """Use the same exact word criteria on fingerprinted BiToD dialogues."""
    vocabulary = {digest: str(i) for i, digest in enumerate(reference['vocabulary'], start=1)}

    @cache
    def encode(word):
        return vocabulary.get(sha256(word.encode()).hexdigest(), '0')

    full_targets = word_stream_targets(
        (row['text_sha256'], tuple(map(encode, transcript_words(row['turn_text'])))) for row in candidates)
    candidate_ids = {row['text_sha256'] for row in candidates}
    encoded_index = defaultdict(lambda: defaultdict(dict))
    scored = {}
    for widths in index.values():
        for width, prefixes in widths.items():
            for prefix, keys in prefixes.items():
                if not (keys := keys & candidate_ids):
                    continue
                encoded = tuple(map(encode, prefix))
                if '0' not in encoded:
                    encoded_index[encoded[0]][width][encoded] = keys
                for key in keys:
                    if len(scored.get(key, ())) < width:
                        scored[key] = encoded
    score_targets = word_stream_targets(scored.items())
    found = set()
    for raw_words, ends in reference['dialogues'].values():
        words = tuple(map(str, raw_words))
        found.update(word_prefix_hits(words, encoded_index))
        found.update(contained_word_hits(words, full_targets))
        for end in ends:
            found.update(contained_word_hits(words[:end], score_targets))
    return found


def reviewed_prefix_matches(reviewed, pending, candidates):
    """Match proposed scoring prefixes anywhere in a hashed prior conversation."""
    if not pending:
        return set()
    wanted = defaultdict(lambda: defaultdict(dict))
    for utterances in candidates:
        turns = []
        for text, digest in zip(utterances, prefix_fingerprints(utterances), strict=True):
            if turn := turn_fingerprint(text):
                turns.append(turn)
            if turns and digest in pending:
                wanted[turns[0]][len(turns)][tuple(turns)] = digest

    matches = set()
    for _, turns in reviewed.values():
        for start, initial in enumerate(turns):
            for width, prefixes in wanted.get(initial, {}).items():
                if match := prefixes.get(tuple(turns[start:start+width])):
                    matches.add(match)
    return matches


def import_group(group, spec, folder, original_schemas):
    path = (folder/spec['input']).resolve()
    root = GROUPS[group]
    prefixes, turn_texts = {}, {}
    if root == 'sgd':
        split = SGD_GROUP_SPLITS[group]
        try:
            texts, frames, files = sgd(path, original_schemas[split], prefixes=prefixes, turn_texts=turn_texts)
        except ValueError as failure:
            raise ValueError(f'{group} must use the original SGD {split} schema: {failure}') from failure
    else:
        texts, frames, files = english(path, spec.get('member'), group, prefixes=prefixes, turn_texts=turn_texts)
    lineage = read((folder/spec['source_ids']).resolve()) if 'source_ids' in spec else {}
    if 'source_ids' in spec:
        files[str((folder/spec['source_ids']).resolve())] = sha((folder/spec['source_ids']).resolve())
        if set(lineage) != texts.keys():
            raise ValueError('The supplied lineage map must cover the imported native dialogue IDs')
    return files, [{'native_id': key, 'origin': list(origin(*lineage.get(key, [root, key]))),
                    'text_sha256': value, 'frames': frames[key], 'prefixes': prefixes.get(key, (set(), set())),
                    'turn_text': turn_texts.get(key, ()) if frames[key] else ()}
                   for key, value in sorted(texts.items())]


def evaluate(groups, prior, *, match_prior_prefixes=None, match_prior_words=None, match_old_scored_words=None,
             match_reviewed_words=None,
             derived_texts=frozenset(), exact_derived_texts=frozenset()):
    old_ids = {(namespace, key) for namespace, (_, keys, _) in prior.items() for key in keys}
    old_text = set().union(*(v[2] for v in prior.values()))
    known_old = old_text | derived_texts
    known_exact = known_old | exact_derived_texts
    def keys(group, row):
        return {origin(GROUPS[group], row['native_id']), tuple(row['origin'])}

    candidates = [(group, r) for group, (_, rows) in groups.items() for r in rows if r['frames']]
    new_ids = Counter(k for group, r in candidates for k in keys(group, r))
    new_text = Counter(r['text_sha256'] for _, r in candidates)
    scored = set().union(*(r['prefixes'][1] for _, r in candidates if 'prefixes' in r))
    new_prefixes = Counter(p for _, r in candidates if 'prefixes' in r for p in r['prefixes'][0] & scored)
    # An extension of an entire old dialogue is still the same source even
    # when every proposed scoring turn is after the old transcript ends.
    extensions = {r['text_sha256'] for _, r in candidates
                  if 'prefixes' in r and r['text_sha256'] not in known_exact
                  and not known_old.isdisjoint(r['prefixes'][0])}
    known = known_old | new_text.keys() | scored
    embedded_old, embedded_new = set(), set()
    shifted_new_texts, shifted_new_prefixes = set(), set()
    for group, row in candidates:
        text = row['text_sha256']
        if keys(group, row) & old_ids or text in known_exact or text in extensions or not row.get('turn_text'):
            continue
        matches = embedded_transcripts(row['turn_text'], known)
        if matches & known_old:
            embedded_old.add(text)
        if matches & new_text.keys():
            embedded_new.add(text)
            embedded_new.update(matches & new_text.keys())
        # Matching a shifted copy of a row's own prefix does not create
        # overlap between dialogues. Both sides of a cross-dialogue match do.
        shifted = (matches & scored) - row.get('prefixes', (set(), set()))[1]
        if shifted:
            shifted_new_texts.add(text)
            shifted_new_prefixes.update(shifted)
    pending = set().union(*(r['prefixes'][1] for g, r in candidates
                            if 'prefixes' in r and not keys(g, r) & old_ids
                            and r['text_sha256'] not in known_exact and r['text_sha256'] not in extensions
                            and r['text_sha256'] not in embedded_old))
    old_prefixes = match_prior_prefixes(pending) if match_prior_prefixes is not None else set()
    known_or_embedded = known_exact | extensions | embedded_old
    novel = [r for group, r in candidates if r.get('turn_text') and not keys(group, r) & old_ids
             and r['text_sha256'] not in known_or_embedded
             and not r['prefixes'][1] & old_prefixes]
    word_index = scored_word_prefixes(novel)
    old_word_hits, old_word_transcripts = (match_prior_words(word_index, novel) if match_prior_words is not None
                                         and word_index else (set(), set()))
    remaining = [row for row in novel if row['text_sha256'] not in old_word_hits | old_word_transcripts]
    embedded_scored = (match_old_scored_words(remaining)
                       if remaining and match_old_scored_words is not None else set())
    remaining = [row for row in remaining if row['text_sha256'] not in embedded_scored]
    reviewed_word_hits = (match_reviewed_words(word_index, remaining)
                          if remaining and match_reviewed_words is not None else set())
    new_word_hits = set()
    if word_index:
        for _, row in candidates:
            words = transcript_words(row.get('turn_text', ()))
            hits = word_prefix_hits(words, word_index) - {row['text_sha256']}
            if hits:
                new_word_hits.update(hits | {row['text_sha256']})
    results = {}
    for group, (files, rows) in groups.items():
        kept, rejected = [], []
        for r in rows:
            if not r['frames']:
                continue
            ids, text = keys(group, r), r['text_sha256']
            why = []
            if ids & old_ids:
                why.append('old_source_id')
            if text in old_text:
                why.append('old_transcript')
            elif text in derived_texts or text in exact_derived_texts:
                why.append('old_derived_transcript')
            if text in extensions:
                why.append('extends_old_transcript')
            if text in embedded_old:
                why.append('contains_old_transcript')
            if not why and 'prefixes' in r and r['prefixes'][1] & old_prefixes:
                why.append('old_scored_prefix')
            if any(new_ids[key] > 1 for key in ids):
                why.append('new_repeated_source_id')
            if new_text[text] > 1:
                why.append('new_repeated_transcript')
            if text in embedded_new:
                why.append('new_embedded_transcript')
            elif not why and 'prefixes' in r and any(new_prefixes[p] > 1 for p in r['prefixes'][0] & scored):
                why.append('new_repeated_scored_prefix')
            elif not why and (text in shifted_new_texts or
                              ('prefixes' in r and r['prefixes'][1] & shifted_new_prefixes)):
                why.append('new_shifted_scored_prefix')
            if not why and text in old_word_hits:
                why.append('old_scored_words')
            if not why and text in old_word_transcripts:
                why.append('contains_old_transcript_words')
            if not why and text in embedded_scored:
                why.append('contains_old_scored_words')
            if not why and text in reviewed_word_hits:
                why.append('overlaps_reviewed_bitod_words')
            if not why and text in new_word_hits:
                why.append('new_repeated_scored_words')
            if why:
                rejected.append({'native_id': r['native_id'], 'origin': r['origin'], 'reasons': why})
            else:
                kept.append({k: v for k, v in r.items() if k not in ('prefixes', 'turn_text')})
        count = sum(len(r['frames']) for r in kept)
        copy = sum(f.get('copy_labels', 0) for r in kept for f in r['frames'])
        labeled = sum(any(f.get('copy_labels', 0) for f in r['frames']) for r in kept)
        # The unchanged paired scorer needs at least two source dialogues for each reported metric.
        missing = []
        if len(kept) < 2:
            missing.append('two_state_dialogues')
        if GROUPS[group] != 'sgd' and labeled < 2:
            missing.append('two_copy_dialogues')
        results[group] = {'input_files': files, 'native_dialogues': len(rows), 'kept_dialogues': len(kept),
                          'kept_frames': count, 'copy_labels': copy, 'copy_labeled_dialogues': labeled,
                          'missing_for_validation': missing, 'ready_for_validation': not missing,
                          'excluded': rejected, 'roster': kept}
    return results


def build_report(args):
    specs = read(args.input)
    if unknown := set(specs) - GROUPS.keys():
        raise ValueError(f'Unknown cohort names: {sorted(unknown)}')
    prior = prior_index(args)
    verify_prior_index(prior)
    reviewed = public_lineage.read_reviewed_bitod()
    prior['bitod'] = (len(reviewed), set(reviewed), {record[0] for record in reviewed.values()})
    original_schemas = original_sgd_schemas(args.sgd)
    groups = {k: import_group(k, specs[k], args.input.parent, original_schemas) if k in specs else ({}, [])
              for k in GROUPS}

    def match_prior(pending):
        matches = prior_prefix_matches(args, pending)
        return matches | reviewed_prefix_matches(reviewed, pending-matches,
                                                (r['turn_text'] for _, rows in groups.values() for r in rows if r['frames']))

    report = evaluate(groups, prior, match_prior_prefixes=match_prior,
                      match_prior_words=lambda index, rows: prior_word_matches(args, index, rows),
                      match_reviewed_words=lambda index, rows: reviewed_word_overlaps(
                          index, rows, public_lineage.read_reviewed_bitod_words()),
                      match_old_scored_words=lambda rows: contains_prior_scored_words(
                          rows, prior_scored_utterances(args, original_schemas)),
                      derived_texts=public_lineage.read_index(include_override_single_turns=False),
                      exact_derived_texts=public_lineage.read_override_single_turns())
    n = sum(r['ready_for_validation'] for r in report.values())
    return {'source': sha(__file__), 'intake_manifest_sha256': sha(args.input), 'read_budget': 1,
            'prior_corpora': {k: v[0] for k, v in prior.items()},
            **reference_index_digests(),
            'groups_ready': n, 'all_ready_for_small_validation': n == len(GROUPS),
            'formal_gates_evaluated': False, 'groups': report}


def run(args):
    report = build_report(args)
    atomic_json(args.output, report)
    print(report['groups_ready'], 'of', len(GROUPS), 'cohorts ready for small validation', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'crosswoz', 'multiwoz', 'multiwoz21', 'sgd', 'spoken-train-dev', 'spoken-test', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
