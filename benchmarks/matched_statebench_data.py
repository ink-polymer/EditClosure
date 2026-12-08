"""Build one frozen raw-program and final-state manifest for all three learners."""

import argparse
import json
from pathlib import Path
import random

from .cross_syntax_data import digest, integer_edit, read_bundle
from .raw_statebench_data import IGNORED, NAMES, VALUES, load_raw_cases, exact_execute
from .updaters import SET, COPY, ADD


TRAIN, DEV, SHORT_TEST = 2048, 256, 256
EPOCHS, BATCH = 8, 32
SEED = 1719
UNWRITTEN = VALUES


def state_vector(state):
    return [state.get(n, UNWRITTEN) for n in NAMES]


def episode(rng, extra_min, extra_max):
    slots = sorted(rng.sample(range(len(NAMES)), rng.choice((2, 3, 4, 6, 8))))
    edits = [(SET, i, rng.randrange(VALUES)) for i in slots]
    for _ in range(rng.randint(extra_min, extra_max)):
        kind = rng.randrange(3)
        target = rng.choice(slots)
        operand = rng.choice(slots) if kind == COPY else rng.randrange(VALUES)
        edits.append((kind, target, operand))
    text = 'Track the current value of each variable after executing the assignments.\n'
    text += '\n'.join(map(integer_edit, edits))
    # A final-state query contains the public register layout and no instance labels.
    text += '\nFinal state:'
    return text, edits


def build(seed, output, official):
    rng = random.Random(seed)
    splits = {}
    consumed = set()
    for split, count, counts in (('train', TRAIN, (2, 8)), ('dev', DEV, (2, 8)),
                                  ('short', SHORT_TEST, (2, 8)), ('long', SHORT_TEST, (32, 64))):
        rows = []
        while len(rows) < count:
            text, edits = episode(rng, *counts)
            if text in consumed:
                continue
            consumed.add(text)
            rows.append({'id': f'{split}-{len(rows):05d}', 'text': text,
                         'labels': state_vector(exact_execute(edits))})
        splits[split] = rows
    cases, _ = load_raw_cases(official)
    # Fixed source-order subset, without using outcomes.
    splits['official'] = [{'id': c.case_id, 'text': c.text+'\nFinal state:', 'family': c.family,
                           'source': c.source_id, 'labels': state_vector(c.expected)} for c in cases]
    record = {'seeds': [17], 'data_seed': seed, 'epochs': EPOCHS, 'batch_size': BATCH,
              'official_bundle_sha256': digest(official), 'splits': splits,
              'targets': 'one 17-register final-state vector per raw program, 100 denotes unwritten',
              'auxiliary_supervision': False}
    with output.open('x') as f:
        json.dump(record, f)
    print({'sha256': digest(output), 'counts': {key: len(value) for key, value in splits.items()},
           'labels_per_train_epoch': len(splits['train'])*len(NAMES)})


def extend(original, official_formats, output):
    data=json.loads(original.read_bytes())
    _,specs,formats=read_bundle(official_formats)
    for name,cases in formats.items():
        rows=[]
        raw=[]
        for c in cases:
            edits=[e for e in map(specs[name].edit,c.frames) if e[0]!=IGNORED]
            lhs={'id':c.case_id,'family':c.family,'source':c.source_id,'labels':state_vector(c.expected)}
            rows.append({**lhs,'text':'Track the current value of each variable after executing the assignments.\n'
                                      +'\n'.join(map(integer_edit,edits))+'\nFinal state:'})
            raw.append({**lhs,'text':c.text+'\nFinal state:'})
        data['splits'][name+'_adapted']=rows
        data['splits'][name+'_raw']=raw
    data['cross_syntax_bundle_sha256']=digest(official_formats)
    data['original_manifest_sha256']=digest(original)
    with output.open('x') as f:
        json.dump(data,f)
    print({'sha256':digest(output),'counts':{k:len(v) for k,v in data['splits'].items()}},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--official', type=Path)
    parser.add_argument('--extend',type=Path)
    parser.add_argument('--cross',type=Path)
    args = parser.parse_args()
    if args.extend:
        extend(args.extend,args.cross,args.output)
    else:
        build(SEED,args.output,args.official)
