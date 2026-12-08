"""Transfer a learned operation/role classifier to unseen public instruction templates."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.io import atomic_json, sha
from .cross_syntax_data import read_bundle
from .matched_torch import foundation
from .projection_stress import frozen_writer
from .qwen_edit_reader import pack_frames
from .raw_statebench_data import NO_EDIT
from .run_raw_statebench import evaluate_stream, reader_counts, summarize
from .updaters import SET, COPY, ADD


SKIP, ASSIGN, INCREMENT, DEST_FIRST, SOURCE_FIRST = range(5)
# These are hand-written semantic paraphrases. No released formatter generates supervision.
TRAIN = {
    SKIP: ('The record notes that REGISTER was NUMBER earlier.', 'Archived observation about REGISTER at NUMBER.',
           'A previous report showed NUMBER for REGISTER.', 'Ignore this comment about REGISTER and NUMBER.',
           'The old value was NUMBER for REGISTER; leave it as is.',
           'This records the former value of REGISTER before the update.',
           'REGISTER used to match REGISTER; this is only a note.',
           'A historian compared REGISTER with REGISTER, without editing either.'),
    ASSIGN: ('Place NUMBER inside REGISTER.', 'Enter NUMBER into REGISTER now.', 'Write NUMBER to REGISTER.',
             'Replace REGISTER with NUMBER.', 'Set REGISTER to NUMBER now.', 'Assign NUMBER to REGISTER.',
             'Store NUMBER in REGISTER.', 'Change the value at REGISTER to NUMBER.'),
    INCREMENT: ('Increment REGISTER by NUMBER, then reduce modulo 100.', 'Increase REGISTER by NUMBER and wrap at 100.',
                'Add NUMBER to the existing value in REGISTER (modulo 100).',
                'To update REGISTER, add NUMBER and take the remainder modulo 100.',
                'Accumulate NUMBER in REGISTER with modulus 100.', 'Advance REGISTER by NUMBER cyclically mod 100.'),
    DEST_FIRST: ('Make REGISTER display whatever REGISTER is showing.', 'Replace REGISTER with the current value of REGISTER.',
                 'Set REGISTER equal to what REGISTER currently displays.', 'Let REGISTER mirror the value of REGISTER.',
                 'Make REGISTER match the current contents of REGISTER.',
                 'Update REGISTER using the value that REGISTER currently has.',
                 'Set REGISTER to what is stored in REGISTER.', 'Put into REGISTER the data from REGISTER.'),
    SOURCE_FIRST: ('Copy the value currently in REGISTER into REGISTER now.', 'Read REGISTER and write the value to REGISTER.',
                   'Transfer the prior value of REGISTER to REGISTER.', 'Copy from REGISTER into REGISTER.',
                   'Move the information held by REGISTER into REGISTER.',
                   'Use the data from REGISTER as the new value for REGISTER.',
                   'Take the contents of REGISTER and put them in REGISTER.'),
}
DEV = {
    SKIP: ('This description of REGISTER at NUMBER only refers to history.',),
    ASSIGN: ('Change REGISTER now so that it holds NUMBER.',),
    INCREMENT: ('Bump REGISTER by NUMBER using wraparound arithmetic modulo 100.',),
    DEST_FIRST: ('Fill REGISTER with the value already present in REGISTER.',),
    SOURCE_FIRST: ('Read from REGISTER and save the result into REGISTER.',),
}


def lexical(spec, frame):
    registers=[]
    operands=[]
    def entity(m):
        registers.append(spec.address[m[1]])
        return 'REGISTER'
    def literal(m):
        operands.append(spec.value[m[1]])
        return 'NUMBER'
    text=spec.value_pattern.sub(literal,spec.entity_pattern.sub(entity,frame))
    return text,tuple(registers),tuple(operands)


def fit(core):
    torch.manual_seed(17)
    train=[(text,kind) for kind,frames in TRAIN.items() for text in frames]
    dev=[(text,kind) for kind,frames in DEV.items() for text in frames]
    tx,_=pack_frames(core,[s for s,_ in train],128)
    dx,_=pack_frames(core,[s for s,_ in dev],128)
    ty=torch.tensor([y for _,y in train],device=core.device)
    dy=torch.tensor([y for _,y in dev],device=core.device)
    model=nn.Sequential(nn.LayerNorm(tx.shape[-1]),nn.Linear(tx.shape[-1],96),nn.GELU(),nn.Linear(96,len(TRAIN))).to(core.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(tx[:,-1].float()),ty).backward()
        opt.step()
    model.eval()
    accuracy=lambda x,y:int((model(x[:,-1].float()).argmax(-1)==y).sum())
    return model,{'train':len(train),'dev':len(dev),'train_correct':accuracy(tx,ty),
                  'dev_correct':accuracy(dx,dy),'training_used_release_templates':False,'updates':90}


@torch.no_grad()
def role_reads(core,model,spec,cases):
    views=[[lexical(spec,frame) for frame in c.frames] for c in cases]
    keys=sorted({(s,len(r),len(v)) for case in views for s,r,v in case
                 if (len(r),len(v)) in ((1,1),(2,0))})
    supervised={f for split in (TRAIN,DEV) for phrases in split.values() for f in phrases}
    if supervised & {s for s,_,_ in keys}:
        raise ValueError('Release instruction overlaps a supervised role paraphrase')
    feats,_=pack_frames(core,[s for s,_,_ in keys],128)
    logits=model(feats[:,-1].float()).cpu()
    decision={}
    for (text,r,v),scores in zip(keys,logits,strict=True):
        allowed=(SKIP,ASSIGN,INCREMENT) if r==1 else (SKIP,DEST_FIRST,SOURCE_FIRST)
        decision[text,r,v]=max(allowed,key=lambda k:float(scores[k]))
    original=[]
    for case in views:
        emissions=[]
        for s,r,v in case:
            label=decision.get((s,len(r),len(v)),SKIP)
            if label==SKIP:
                emissions.append(NO_EDIT)
            elif label in (ASSIGN,INCREMENT):
                emissions.append((SET if label==ASSIGN else ADD,r[0],v[0]))
            else:
                emissions.append((COPY,r[0],r[1]) if label==DEST_FIRST else (COPY,r[1],r[0]))
        original.append(tuple(emissions))
    return original, [{'shape':text,'registers':r,'literals':v,'decision':label} for (text,r,v),label in decision.items()]


def run(args):
    torch.set_num_threads(1)
    core,gate=foundation(args.encoder)
    frozen=json.loads(args.prior_result.read_bytes())
    if frozen['encoder_gate']!=gate:
        raise ValueError('Foundation differs since the earlier gate')
    updater=frozen_writer(frozen['runs'][0]['certificate']).to(core.device)
    updater.project=True
    model,training=fit(core)
    print({'role_training':training},flush=True)
    meta,specs,formats=read_bundle(args.data)
    result={}
    for name,cases in formats.items():
        predictions,shapes=role_reads(core,model,specs[name],cases)
        counts=reader_counts(cases,predictions)
        state=evaluate_stream(updater,cases,predictions,core.device)
        totals={k:sum(r[k] for r in counts) for k in ('frames','exact_frames','true_edits','correct_edits','spurious_edits')}
        print({'format':name,'counts':totals,'scores':summarize(state['rows'])},flush=True)
        result[name]={'counts':totals,'reader_rows':counts,'state':state,'role_shapes':shapes}
    atomic_json(args.output,{'data_sha256':sha(args.data),'source_sha256':sha(__file__),
                             'writer_source_sha256':sha(args.prior_result),'device':torch.cuda.get_device_name(core.device),
                             'gate':gate,'dataset_revision':meta['revision'],'training':training,'results':result})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('data','encoder','prior-result','output'):
        p.add_argument(f'--{flag}',type=Path,required=True)
    run(p.parse_args())
