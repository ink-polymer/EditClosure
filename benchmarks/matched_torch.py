"""Shared final-state supervision for projected updates and supervised whole-context Qwen3."""

import argparse
import json
from itertools import product
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.data import digest, sample_case
from experiments.io import atomic_json, read_frozen_run, sha
from experiments.quality import gate_passes
from experiments.run import read_all, restore_encoder
from .matched_statebench_data import UNWRITTEN, state_vector
from .raw_statebench_data import IGNORED, NAMES, VALUES, exact_execute, exact_grammar, frame_text
from .run_raw_statebench import passing_encoder
from .updaters import ADD, COPY, LocalWriter, decode, encode, rational_gate_error, select_operands, sign_code


SEED = 17
SLOTS, CLASSES, BITS = len(NAMES), VALUES+1, 7


def foundation(root):
    cfg, data, weights, gate = passing_encoder(root)
    device=torch.device('cuda:0')
    if not torch.cuda.get_device_name(device).startswith('NVIDIA A100'):
        raise ValueError('This run requires A100')
    core, _ = restore_encoder(cfg, SEED, device, weights, False, data['sha256'])
    core.freeze()
    return core, gate


def packed_tokens(rows, tokenizer):
    seqs = tokenizer([r['text'] for r in rows], add_special_tokens=False,)['input_ids']
    width = max(map(len, seqs))
    ids = np.full((len(seqs), width), tokenizer.pad_token_id, dtype=np.int32)
    for i, row in enumerate(seqs):
        ids[i, :len(row)] = row
    return ids, np.asarray(list(map(len, seqs)), dtype=np.int32)


def prepare(args):
    core, gate = foundation(args.encoder)
    data = json.loads(args.data.read_bytes())
    rng = np.random.default_rng(SEED)
    out = {'data_sha256': np.array(sha(args.data)), 'gate_json': np.array(json.dumps(gate)),
           'epochs': np.array(data['epochs']), 'batch_size': np.array(data['batch_size']),
           'order': np.stack([rng.permutation(len(data['splits']['train'])) for _ in range(data['epochs'])])}
    for name, rows in data['splits'].items():
        ids, length = packed_tokens(rows, core.backbone.tokenizer)
        out[name+'_ids'] = ids
        out[name+'_length'] = length
        out[name+'_labels'] = np.asarray([r['labels'] for r in rows], dtype=np.int32)
        if args.routes:
            sequences=[program(r['text']) for r in rows]
            operations=np.full((len(rows),max(map(len,sequences),default=0),3),IGNORED,dtype=np.int32)
            for i, seq in enumerate(sequences):
                if seq:
                    operations[i,:len(seq)]=seq
            out[name+'_routes']=operations
            if name=='train':
                out['train_prior']=np.asarray([state_vector(exact_execute(p[:-1])) for p in sequences],dtype=np.int32)
                out['train_final_edits']=np.asarray([p[-1] for p in sequences],dtype=np.int32)
    with args.tokens.open('xb') as f:
        np.savez_compressed(f, **out)
    print({'tokens': {k: int(v.sum()) for k, v in out.items() if k.endswith('_length')},
           'gate': gate, 'source': sha(args.data)}, flush=True)


def analytic_gate(inputs, targets):
    """Public Boolean initializer: a signed cube indicator for each of eight vertices."""
    model = nn.Sequential(nn.Linear(3,8), nn.ReLU(), nn.Linear(8,targets.shape[1]))
    with torch.no_grad():
        model[0].weight.copy_(inputs)
        model[0].bias.fill_(-2)
        model[2].weight.copy_(targets.T)
        model[2].bias.zero_()
    return model


class TrainableProjector(LocalWriter):
    def add_bits(self, left, right):
        carry = -torch.ones_like(left[:,0])
        digits = []
        for a,b in zip(left.unbind(-1), right.unbind(-1), strict=True):
            raw = self.adder(torch.stack((a,b,carry),dim=-1))
            bits = raw + (sign_code(raw)-raw).detach()
            digit,carry = bits.unbind(-1)
            digits.append(digit)
        return torch.stack(digits,dim=-1),carry


def init_projector():
    inputs = torch.tensor(list(product((-1., 1.), repeat=3)))
    count=(inputs>0).sum(-1)
    target = torch.stack((count % 2, count//2),dim=-1).float()*2-1
    copy = inputs[:,1:2]
    return TrainableProjector(analytic_gate(inputs,copy), analytic_gate(inputs,target),VALUES,True), (inputs,copy,target)


def program(text):
    return tuple(e for e in map(exact_grammar,frame_text(text)) if e[0]!=IGNORED)


def state_loss(logits, labels, balanced, factorized=False):
    if factorized:
        written=labels!=UNWRITTEN
        presence=F.binary_cross_entropy_with_logits(logits[...,UNWRITTEN],(~written).float())
        return .5*presence+.5*F.cross_entropy(logits[...,:UNWRITTEN][written],labels[written])
    loss=F.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none')
    if not balanced:
        return loss.mean()
    written=labels.flatten()!=UNWRITTEN
    return .5*loss[written].mean()+.5*loss[~written].mean()


def train_projector(args, data, arr, device):
    model, (cube, copy, adder) = init_projector()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.)
    rows = data['splits']['train']
    programs=[program(row['text']) for row in rows]
    prior=torch.tensor([state_vector(exact_execute(p[:-1])) for p in programs],device=device)
    edits=torch.tensor([p[-1] for p in programs],device=device)
    values=torch.tensor(arr['train_labels'],device=device,dtype=torch.long)
    codes=encode(torch.arange(VALUES,device=device),BITS)
    for epoch, order in enumerate(arr['order'],1):
        losses=[]
        for ix in torch.tensor(order,device=device).split(int(arr['batch_size'])):
            selected=edits[ix]
            initial=prior[ix]
            state=encode(initial.clamp_max(VALUES-1),BITS)
            kind, address, old, operand=select_operands(state,selected)
            tag=(kind[:,None]==COPY).expand_as(old).float()*2-1
            score=model.writer(torch.stack((old,operand,tag),dim=-1)).squeeze(-1)
            add=kind==ADD
            if add.any():
                score[add]=model.add_modulo(old[add],operand[add])
            # Every head receives the same vector. Public routing fixes unaffected registers.
            row=torch.arange(len(ix),device=device)
            logits=F.one_hot(initial,CLASSES).float()*40
            if args.factorized:
                logits[...,UNWRITTEN]=torch.where(initial==UNWRITTEN,40.,-40.)
            logits[row,address]=torch.cat((3*(score@codes.T), score.new_full((len(ix),1),-40)),dim=-1)
            loss=state_loss(logits,values[ix],args.balanced,args.factorized)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print({'arm':'projected','epoch':epoch,'loss':float(torch.stack(losses).mean())},flush=True)
    model.eval()
    error_w=rational_gate_error(model.writer.cpu(),cube,copy)
    error_a=rational_gate_error(model.adder.cpu(),cube,adder)
    if not(error_w<1 and error_a<1):
        raise RuntimeError('Matched projected gates failed their unchanged sign certificate')
    torch.save(model.state_dict(),args.output.with_suffix('.pt'))
    results={}
    for split, rows in data['splits'].items():
        if split=='train': continue
        predictions=[]
        for start in range(0,len(rows),48):
            chunk=rows[start:start+48]
            predictions.extend(eval_projected(model.to(device),[program(r['text']) for r in chunk],device))
        results[split]=score_rows(rows,predictions)
    return results, {'write_max_error':str(error_w),'adder_max_error':str(error_a),
                     'trainable_parameters':sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def eval_projected(model, programs, device):
    state=encode(torch.zeros((len(programs),SLOTS),device=device,dtype=torch.long),BITS)
    written=torch.zeros((len(programs),SLOTS),device=device,dtype=torch.bool)
    slices=[]
    for t in range(max(map(len,programs))):
        indices=[i for i,seq in enumerate(programs) if t<len(seq)]
        slices.append((torch.tensor(indices),torch.tensor([programs[i][t] for i in indices])))
    for rows, edit in slices:
        ix, ops = rows.to(device), edit.to(device)
        state[ix]=model(state[ix],ops)
        written[ix,ops[:,1]]=True
    return torch.where(written,decode(state),UNWRITTEN).cpu().tolist()


def score_rows(rows,predictions):
    results=[]
    for r, prediction in zip(rows,predictions,strict=True):
        if len(prediction)!=SLOTS:
            raise ValueError('Prediction width differs from the shared target')
        results.append({'id':r['id'],'family':r.get('family'), 'source':r.get('source'),
                        'prediction':prediction, 'exact':prediction==r['labels']})
    return results


class FullContext(nn.Module):
    def __init__(self, core, attentional=False, tuning=False):
        super().__init__()
        self.enc=core.backbone
        self.attentional=attentional
        self.tuning=tuning
        self.read=(ContextReadout(self.enc.dim) if attentional else
                   nn.Sequential(nn.LayerNorm(self.enc.dim),nn.Linear(self.enc.dim,256),nn.GELU(),nn.Linear(256,SLOTS*CLASSES)))

    def features(self,ids,length):
        mask=torch.arange(ids.shape[1],device=ids.device)[None,:]<length[:,None]
        with torch.set_grad_enabled(self.tuning and torch.is_grad_enabled()):
            hidden,_=self.enc(self.enc.embed(ids),mask)
        return hidden if self.attentional else hidden[torch.arange(len(ids),device=ids.device),length-1]

    def labels_from_features(self,features,length):
        if self.attentional:
            return self.read(features.float(),length)
        return self.read(features.float()).reshape(len(features),SLOTS,CLASSES)

    def forward(self, ids,length):
        return self.labels_from_features(self.features(ids,length),length)


class ContextReadout(nn.Module):
    """A query for each public register can read any token in the full Qwen3 context."""
    def __init__(self, dim):
        super().__init__()
        self.query=nn.Parameter(torch.randn(SLOTS,128)*.05)
        self.kv=nn.Linear(dim,256)
        self.endpoint=nn.Linear(dim,128)
        self.decode=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,CLASSES))

    def forward(self,features,length):
        k,v=self.kv(features).chunk(2,dim=-1)
        q=self.query.unsqueeze(0).expand(len(features),-1,-1)
        final=self.endpoint(features[torch.arange(len(features),device=features.device),length-1])
        mask=torch.arange(features.shape[1],device=features.device)[None,:]<length[:,None]
        read=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask[:,None,None,:]).squeeze(1)
        return self.decode(read+q+final[:,None])


@torch.no_grad()
def retest_adapted_gate(core,root):
    _,cfg,data,_=read_frozen_run(root)
    policy=cfg['quality_gate']
    frozen=json.loads((root/'seed_17'/'encoder'/'initial_validation_quality.json').read_bytes())
    rng=random.Random(cfg['data_seed']+9107)
    row=0
    total=correct=exact=ones=0
    predictions=[]
    prior_length=core.backbone.max_length
    core.backbone.max_length=cfg['model']['max_length']
    core.backbone.base.set_attn_implementation('eager')
    try:
        for entry in data['splits']['validation'][:policy['programs']]:
            for rep in range(policy['replicates']):
                case=sample_case(entry,rng,1,cfg['protocol'])
                p,x=case['program'],case['initial']
                reference=frozen['records'][row]
                if (reference['program_id'],reference['replicate'],reference['initial'])!=(entry['id'],rep,x):
                    raise ValueError('Candidate gate changed frozen input cases')
                qrng=random.Random(int(digest([cfg['data_seed'],entry['id'],rep,'quality_queries'])[:12],16))
                prediction=read_all(core,core.encode([p],[x]),p.n,qrng)
                y=reference['truth']
                predictions.append(prediction)
                exact+=int(prediction==y)
                correct+=sum(a==b for a,b in zip(prediction,y,strict=True))
                total+=len(y)
                ones+=sum(y)
                row+=1
    finally:
        core.backbone.max_length=prior_length
        core.backbone.base.set_attn_implementation('sdpa')
    if row!=len(frozen['records']):
        raise ValueError('Incomplete gate replay')
    majority=max(ones,total-ones)
    return {'passed':gate_passes(correct,total,exact,row,majority,policy),'accuracy':correct/total,
            'exact_case_accuracy':exact/row,'majority_gain':(correct-majority)/total,
            'correct':correct,'total':total,'exact':exact,'cases':row,'policy':policy,
            'predictions':predictions,
            'reference_sha256':sha(root/'seed_17'/'encoder'/'initial_validation_quality.json')}


def train_qwen(args,data,arr,device):
    core,gate=foundation(args.encoder)
    if gate!=json.loads(str(arr['gate_json'])):
        raise ValueError('Tokenization used a different certified checkpoint')
    core.backbone.base.set_attn_implementation('sdpa')
    core.backbone.max_length=core.backbone.base.config.max_position_embeddings
    adapters={}
    if args.tune_top:
        lower=core.backbone.layers-args.tune_top
        for name,p in core.backbone.base.named_parameters():
            layer=re.search(r'\.layers\.(\d+)\.',name)
            if 'lora_' in name and layer and int(layer[1])>=lower:
                p.requires_grad_(True)
                adapters[name]=p
        if not adapters:
            raise ValueError('No final-layer LoRA weights found')
    model=FullContext(core,args.attention_head,bool(adapters)).to(device).eval()
    groups=[{'params':model.read.parameters(),'lr':.001}]
    if adapters:groups.append({'params':list(adapters.values()),'lr':2e-6,'weight_decay':0.})
    opt=torch.optim.AdamW(groups,weight_decay=.01)
    initial=torch.as_tensor(arr['train_labels'],device=device,dtype=torch.long)
    lengths=torch.as_tensor(arr['train_length'],device=device,dtype=torch.long)
    train_ids=torch.as_tensor(arr['train_ids'],device=device,dtype=torch.long)
    if not adapters:
        features=torch.cat([model.features(train_ids[i:i+24],lengths[i:i+24]).to(torch.bfloat16)
                            for i in range(0,len(initial),24)])
    for epoch,order in enumerate(arr['order'],1):
        losses=[]
        for ix in torch.as_tensor(order,device=device).split(int(arr['batch_size'])):
            logits=(model(train_ids[ix,:int(lengths[ix].max())],lengths[ix]) if adapters
                    else model.labels_from_features(features[ix],lengths[ix]))
            loss=state_loss(logits,initial[ix],args.balanced,args.factorized)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print({'arm':'qwen_full_context','epoch':epoch,'loss':float(torch.stack(losses).mean())},flush=True)
    weights=args.output.with_suffix('.pt')
    torch.save({'readout':model.read.state_dict(),'qwen_lora':{k:p.detach() for k,p in adapters.items()}},weights)
    details={'trainable_parameters':sum(p.numel() for p in model.read.parameters())+sum(p.numel() for p in adapters.values()),
             'checkpoint':gate['encoder_sha256'],'attention_readout':args.attention_head,
             'lora_tail_layers':args.tune_top,'lora_learning_rate':2e-6 if adapters else None,
             'task_weights_sha256':sha(weights)}
    if adapters:
        details['adapted_gate']=retest_adapted_gate(core,args.encoder)
        print({'arm':'qwen_adapted_gate','quality':{k:v for k,v in details['adapted_gate'].items()
                                                  if k!='predictions'}},flush=True)
        if not details['adapted_gate']['passed']:
            return {},details
    results={}
    with torch.no_grad():
        for split,rows in data['splits'].items():
            if split=='train':continue
            predictions=[]
            for i in range(0,len(rows),8):
                length=torch.as_tensor(arr[split+'_length'][i:i+8],device=device,dtype=torch.long)
                ids=torch.as_tensor(arr[split+'_ids'][i:i+8,:int(length.max())],device=device,dtype=torch.long)
                logits=model(ids,length)
                pred=(torch.where(logits[...,UNWRITTEN]>=0,UNWRITTEN,logits[...,:UNWRITTEN].argmax(-1))
                      if args.factorized else logits.argmax(-1))
                predictions.extend(pred.cpu().tolist())
            results[split]=score_rows(rows,predictions)
    return results,details


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    _,_,_,gate=passing_encoder(args.encoder)
    device=torch.device('cuda:0')
    data=json.loads(args.data.read_bytes())
    tokens=np.load(args.tokens,allow_pickle=False)
    if str(tokens['data_sha256'])!=sha(args.data) or gate!=json.loads(str(tokens['gate_json'])):
        raise ValueError('Shared manifest or admitted gate differs')
    begin=perf_counter()
    result, details=(train_projector if args.arm=='projected' else train_qwen)(args,data,tokens,device)
    atomic_json(args.output,{'arm':args.arm,'data_sha256':sha(args.data),'tokens_sha256':sha(args.tokens),
                            'training_examples':len(data['splits']['train']), 'epochs':int(tokens['epochs']),
                            'iterations':len(tokens['order'])*len(data['splits']['train'])//int(tokens['batch_size']),
                            'seed':SEED,'slots':SLOTS,'gate':gate,'balanced_state_loss':args.balanced,
                            'factorized_state_loss':args.factorized,'device':torch.cuda.get_device_name(device),
                            'seconds':perf_counter()-begin,'details':details,'results':result})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=('prepare','projected','qwen'),required=True)
    for flag in ('encoder','data','tokens'):
        parser.add_argument(f'--{flag}',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--balanced',action='store_true')
    parser.add_argument('--attention-head',action='store_true')
    parser.add_argument('--routes',action='store_true')
    parser.add_argument('--tune-top',type=int,default=0)
    parser.add_argument('--factorized',action='store_true')
    args=parser.parse_args()
    prepare(args) if args.arm=='prepare' else run(args)
