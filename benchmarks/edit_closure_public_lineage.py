"""Verified links from public synthetic releases to previously used dialogue sources."""

import gzip
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

from experiments.io import sha


INDEX = Path(__file__).resolve().parent/'results'/'edit_closure_blind_intake_20261126'/'derived-transcripts-20261130.json.gz'
INDEX_SHA = '95b587282cf49ac5f1c85e045dc23b9b432b1966ae794443f4ac2e816d995cc4'
BITOD_INDEX = INDEX.with_name('bitod-reviewed-transcripts-20261201.json.gz')
BITOD_INDEX_SHA = 'a0e89161f56ac688c784458865ba37cf094cdab57424b05676793bb4032c6238'
BITOD_WORDS = INDEX.with_name('bitod-reviewed-words-20261202.json.gz')
BITOD_WORDS_SHA = 'dab67dc1df7851bdd4f36eacaeea5184d3c7849c295b5a8800ef480c51c5ffad'
COD_INDEX = INDEX.with_name('cod-derived-transcripts-20261201.json')
COD_INDEX_SHA = '9689eb24ed4d5e8856d201874533544b2c0f742f0a2c6ae2aecc1b322624ec9b'
TITAN_INDEX = INDEX.with_name('titan-derived-transcripts-20261201.json')
TITAN_INDEX_SHA = 'ada68fc64256aea081bd0462d45b9079c35dafb96fcc436374c8f154df4c4e96'
SPOKENTOD_INDEX = INDEX.with_name('spokentod-derived-transcripts-20261201.json')
SPOKENTOD_INDEX_SHA = '8329910c94e7170151ba64ada5affe58159df73c41a6a381458c738526958837'
DIALOGIC_INDEX = INDEX.with_name('dialogic-derived-transcripts-20261201.json')
DIALOGIC_INDEX_SHA = '7cbdf08dbe6929a7933af86ebcafb194bfa39554cdd96430a1a92e5c078854fe'
SGD_TEMPLATE_INDEX = INDEX.with_name('sgd-template-derived-transcripts-20261202.json.gz')
SGD_TEMPLATE_INDEX_SHA = 'ef809ea333c3c4b26bb2ee47ec8b5d0b18ea0de87100af02e6717ac3dc140501'
TFT_INDEX = INDEX.with_name('tft-derived-transcripts-20261201.json')
TFT_INDEX_SHA = '75f6efdcd32167b40d71c4ec93fc2f35d751a360a83ba9fb0de24ef596a3a754'
NEURALWOZ_INDEX = INDEX.with_name('neuralwoz-taxi-derived-transcripts-20261201.json')
NEURALWOZ_INDEX_SHA = '02cafd041da17be92f3a468defb4ff1477ea2c0236750b88e7cb8fea673475d5'
OUT_OF_SCHEMA_INDEX = INDEX.with_name('out-of-schema-derived-transcripts-20261201.json')
OUT_OF_SCHEMA_INDEX_SHA = 'cf33092a10d9c79704c5825370ee9feb757cf4a718b3094985353eef981c3dd3'
CONVLAB_SGD_INDEX = INDEX.with_name('convlab-sgd-original-ids-20261201.json.gz')
CONVLAB_SGD_INDEX_SHA = 'f7a498e88e19a2d4fc843c991bea8e4fffbbe94dac820c7fcb62e31637e3a60d'
GEM_SGD_INDEX = INDEX.with_name('gem-sgd-original-ids-20261202.json.gz')
GEM_SGD_INDEX_SHA = '183735d5da5fc552baf9d8d4d6e066ce644e714bf2505a9f4b68697edd4cb8a3'
NLSI_AUDIT = INDEX.with_name('nlsi-sgd-source-audit-20261202.json')
NLSI_AUDIT_SHA = 'ece2e1b2a0c51dded54f2c950069800eeda08387d0c134fc735839fb6640191d'
MTU_EVAL_AUDIT = INDEX.with_name('mtu-eval-source-audit-20261201.json')
MTU_EVAL_AUDIT_SHA = 'd6958f9e040c65130b081bcf22af957ce91533b9159cb35603c76fa95846d2bb'
OVERRIDE_INDEX = INDEX.with_name('override-sgd-gold-lineage-20261201.json')
OVERRIDE_INDEX_SHA = '2cea846c6ebfaef4000771e5280511e490f0ba806dd286dd86ed4a0ab592dc20'
OVERRIDE_SINGLE_TURNS = INDEX.with_name('override-single-turn-fingerprints-20261201.json')
OVERRIDE_SINGLE_TURNS_SHA = '34cdf177f3f103ce6f6dace229f9edba87aac17682684bc07fe536cc0fc00f64'
HISTORICAL_DIALOGUE_INDEX = INDEX.with_name('historical-dialogue-variant-index-20261201.json')
HISTORICAL_DIALOGUE_INDEX_SHA = 'fda181dc6a90bb8e830570fa1c7657bd3fe2b35c53ada8d0b2faf5be5d16ba89'
DSTC11_INDEX = INDEX.with_name('dstc11-multiwoz-lineage-20261201.json')
DSTC11_INDEX_SHA = '736688012c0fd5b123633c1fea0852d93842a6e40169988fd89e34342b6b4f17'
FRAMELY_CROSSWOZ_AUDIT = INDEX.with_name('framely-crosswoz-source-audit-20261202.json')
FRAMELY_CROSSWOZ_AUDIT_SHA = '1391ce15ed08edfa0646180ba50bb7904fbd762529138314a5b1fc6b79f60296'
SMWOZ_PARENT = re.compile(
    r'([a-z]+[0-9]+)\.json_generated_[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}'
)


def smwoz_parent(identifier):
    match = SMWOZ_PARENT.fullmatch(identifier.casefold())
    return match[1] if match else None


def read_out_of_schema():
    data = OUT_OF_SCHEMA_INDEX.read_bytes()
    if sha256(data).hexdigest() != OUT_OF_SCHEMA_INDEX_SHA:
        raise ValueError('The verified D-SGD and D-MultiWOZ source index changed')
    return json.loads(data)


@lru_cache(maxsize=1)
def read_convlab_sgd_ids():
    data = CONVLAB_SGD_INDEX.read_bytes()
    if sha256(data).hexdigest() != CONVLAB_SGD_INDEX_SHA:
        raise ValueError('The verified ConvLab SGD dialogue order changed')
    return json.loads(gzip.decompress(data))


@lru_cache(maxsize=1)
def read_gem_sgd_ids():
    data = GEM_SGD_INDEX.read_bytes()
    if sha256(data).hexdigest() != GEM_SGD_INDEX_SHA:
        raise ValueError('The verified GEM SGD lineage index changed')
    return json.loads(gzip.decompress(data))


@lru_cache(maxsize=1)
def read_nlsi_ids():
    data = NLSI_AUDIT.read_bytes()
    if sha256(data).hexdigest() != NLSI_AUDIT_SHA:
        raise ValueError('The verified NLSI source audit changed')
    return json.loads(data)['parent_ids']


@lru_cache(maxsize=1)
def read_framely_crosswoz_ids():
    data = FRAMELY_CROSSWOZ_AUDIT.read_bytes()
    if sha256(data).hexdigest() != FRAMELY_CROSSWOZ_AUDIT_SHA:
        raise ValueError('The verified Framely CrossWOZ lineage audit changed')
    return frozenset(json.loads(data)['english_original_ids'])


@lru_cache(maxsize=1)
def read_mtu_eval_origins():
    data = MTU_EVAL_AUDIT.read_bytes()
    if sha256(data).hexdigest() != MTU_EVAL_AUDIT_SHA:
        raise ValueError('The verified MTU-Eval lineage audit changed')
    sources = {}
    for subset in json.loads(data)['files'].values():
        for row in subset['exact_contiguous_user_turn_matches']:
            if len(row['original_sources']) == 1:
                corpus, _, parent = row['original_sources'][0]
                sources[row['published_id'].casefold()] = (corpus, parent)
    return sources


@lru_cache(maxsize=1)
def read_override():
    data = OVERRIDE_INDEX.read_bytes()
    if sha256(data).hexdigest() != OVERRIDE_INDEX_SHA:
        raise ValueError('The verified OVERRIDE source index changed')
    return json.loads(data)


def read_override_single_turns():
    data = OVERRIDE_SINGLE_TURNS.read_bytes()
    if sha256(data).hexdigest() != OVERRIDE_SINGLE_TURNS_SHA:
        raise ValueError('The verified OVERRIDE single-turn index changed')
    return frozenset(json.loads(data))


@lru_cache(maxsize=1)
def read_historical_dialogue_variants():
    data = HISTORICAL_DIALOGUE_INDEX.read_bytes()
    if sha256(data).hexdigest() != HISTORICAL_DIALOGUE_INDEX_SHA:
        raise ValueError('The verified historical dialogue variant index changed')
    return json.loads(data)


def read_dstc11():
    data = DSTC11_INDEX.read_bytes()
    if sha256(data).hexdigest() != DSTC11_INDEX_SHA:
        raise ValueError('The verified DSTC11 transcript index changed')
    return json.loads(data)


def read_index(*, include_override_single_turns=True):
    if sha(INDEX) != INDEX_SHA:
        raise ValueError('The verified derived-dialogue source index changed')
    data = json.loads(gzip.decompress(INDEX.read_bytes()))
    cod = COD_INDEX.read_bytes()
    if sha256(cod).hexdigest() != COD_INDEX_SHA:
        raise ValueError('The verified COD transcript index changed')
    titan = TITAN_INDEX.read_bytes()
    if sha256(titan).hexdigest() != TITAN_INDEX_SHA:
        raise ValueError('The verified TITAN transcript index changed')
    spokentod = SPOKENTOD_INDEX.read_bytes()
    if sha256(spokentod).hexdigest() != SPOKENTOD_INDEX_SHA:
        raise ValueError('The verified SpokenTOD transcript index changed')
    dialogic = DIALOGIC_INDEX.read_bytes()
    if sha256(dialogic).hexdigest() != DIALOGIC_INDEX_SHA:
        raise ValueError('The verified Dialogic transcript index changed')
    sgd_templates = SGD_TEMPLATE_INDEX.read_bytes()
    if sha256(sgd_templates).hexdigest() != SGD_TEMPLATE_INDEX_SHA:
        raise ValueError('The verified SGD template transcript index changed')
    tft = TFT_INDEX.read_bytes()
    if sha256(tft).hexdigest() != TFT_INDEX_SHA:
        raise ValueError('The verified TFT transcript index changed')
    neuralwoz = NEURALWOZ_INDEX.read_bytes()
    if sha256(neuralwoz).hexdigest() != NEURALWOZ_INDEX_SHA:
        raise ValueError('The verified NeuralWOZ transcript index changed')
    out_of_schema = {digest for records in read_out_of_schema().values() for _, digest in records.values()}
    override = {digest for _, digest in read_override().values()}
    if not include_override_single_turns:
        override.difference_update(read_override_single_turns())
    historical = {digest for variants in read_historical_dialogue_variants().values() for digest in variants}
    return set(json.loads(cod)).union(json.loads(titan), json.loads(spokentod), json.loads(dialogic),
                                     json.loads(gzip.decompress(sgd_templates))['parents_by_transcript'],
                                     json.loads(tft), json.loads(neuralwoz), out_of_schema, override, historical,
                                     read_dstc11(), *data['transcripts'].values())


def read_reviewed_bitod():
    data = BITOD_INDEX.read_bytes()
    if sha256(data).hexdigest() != BITOD_INDEX_SHA:
        raise ValueError('The reviewed BiToD transcript index changed')
    return json.loads(gzip.decompress(data))['dialogues']


def read_reviewed_bitod_words():
    data = BITOD_WORDS.read_bytes()
    if sha256(data).hexdigest() != BITOD_WORDS_SHA:
        raise ValueError('The reviewed BiToD word index changed')
    return json.loads(gzip.decompress(data))
