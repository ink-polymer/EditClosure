"""Learned encoder/reader and state-only updater; no symbolic executor here."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import copy
import math
import re

import torch
from torch import nn

from .data import OPS,context_text
from .checks import require


class Meter:
    def __init__(self):self.counts=Counter();self.role='unassigned'
    @contextmanager
    def scope(self,name):
        old=self.role;self.role=name
        try:yield
        finally:self.role=old
    def add(self,batch,length,dim,layers,ff,key_length=None,gated=False):
        k=length if key_length is None else key_length
        self.counts[self.role+'_calls']+=1
        self.counts[self.role+'_sequences']+=batch
        self.counts[self.role+'_padded_tokens']+=batch*length
        # Approximate forward arithmetic, NOT profiler-certified exact FLOPs.
        self.counts[self.role+'_forward_flops_estimate']+=int(batch*layers*(8*length*dim**2+(6 if gated else 4)*length*dim*ff+4*length*k*dim))
    def snapshot(self):return dict(self.counts)


class DSLTokenizer:
    def __init__(self,max_nodes):
        self.max_nodes=max_nodes
        words=['<pad>','<bos>','<eos>','PROGRAM','VALUES','SET','QUERY','RULE','OLD','B0','B1','V']+list(OPS)+[f'D{i}' for i in range(10)]
        self.words=list(dict.fromkeys(words));self.ids={w:i for i,w in enumerate(self.words)}
        self.pad_token_id=0
    def encode(self,text):
        tokens=[]
        for token in text.split():
            match=re.fullmatch(r'v(\d+)',token)
            if match:
                if int(match[1])>=self.max_nodes:raise ValueError('Variable exceeds configured maximum')
                tokens.extend([self.ids['V']]+[self.ids['D'+digit] for digit in match[1]])
            else:tokens.append(self.ids[token])
        return [1]+tokens+[2]
    def __len__(self):return len(self.words)


class TinyBackbone(nn.Module):
    def __init__(self,cfg,meter):
        super().__init__();self.meter=meter
        self.tokenizer=DSLTokenizer(cfg['max_nodes'])
        self.dim=cfg['tiny_dim'];self.layers=cfg['tiny_layers'];self.ff=4*self.dim
        self.max_length=cfg['max_length'];self.causal=False
        self.embedding=nn.Embedding(len(self.tokenizer),self.dim,padding_idx=0)
        positions=torch.arange(self.max_length)[:,None]
        frequencies=torch.exp(torch.arange(0,self.dim,2)*(-math.log(10000.)/self.dim))
        sinusoid=torch.zeros(self.max_length,self.dim)
        sinusoid[:,0::2]=torch.sin(positions*frequencies);sinusoid[:,1::2]=torch.cos(positions*frequencies)
        self.register_buffer('position',sinusoid,persistent=False)
        layer=nn.TransformerEncoderLayer(self.dim,cfg['tiny_heads'],self.ff,dropout=0.,batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,self.layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(self.dim)
    def embed(self,ids):return self.embedding(ids)
    def forward(self,embeds,mask,cache=None,use_cache=False):
        if cache is not None or use_cache:raise ValueError('Tiny bidirectional backend has no exact KV-cache reuse')
        if embeds.shape[1]>self.max_length:raise ValueError('Context exceeds configured max_length; truncation is forbidden')
        pos=(mask.long().cumsum(-1)-1).clamp_min(0)
        self.meter.add(len(embeds),embeds.shape[1],self.dim,self.layers,self.ff)
        h=self.transformer(embeds+self.position[pos],src_key_padding_mask=~mask.bool())
        return self.norm(h),None


class HFBackbone(nn.Module):
    def __init__(self,cfg,meter,allow_download=False):
        super().__init__();self.meter=meter;self.causal=True
        try:
            from transformers import AutoModel,AutoTokenizer,GPT2Config,GPT2Model
        except ImportError as exc:
            raise RuntimeError('HF dependencies are incompatible. Use experiments/.venv or the pinned requirements-hf.txt; the tiny backend needs only torch/numpy.') from exc
        self.max_length=cfg['max_length']
        if cfg.get('hf_random_contract_test',False):
            self.tokenizer=DSLTokenizer(cfg['max_nodes'])
            if cfg['hf_random_contract_test']=='qwen3':
                from transformers import Qwen3Config,Qwen3Model
                config=Qwen3Config(vocab_size=len(self.tokenizer),hidden_size=32,intermediate_size=64,
                    num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                    max_position_embeddings=self.max_length,attention_dropout=0.)
                self.base=Qwen3Model(config)
            else:
                config=GPT2Config(vocab_size=len(self.tokenizer),n_embd=32,n_layer=1,n_head=4,
                                  n_positions=self.max_length,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)
                self.base=GPT2Model(config)
        else:
            name=cfg['hf_model'];revision=cfg['hf_revision']
            if not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('Pin an immutable 40-character HF revision')
            self.tokenizer=AutoTokenizer.from_pretrained(name,revision=revision,local_files_only=not allow_download,trust_remote_code=False)
            if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
            dtype={'float32':torch.float32,'bfloat16':torch.bfloat16,'float16':torch.float16}[cfg['hf_dtype']]
            self.base=AutoModel.from_pretrained(name,revision=revision,local_files_only=not allow_download,
                trust_remote_code=False,torch_dtype=dtype,attn_implementation='eager')
        self.base.config.use_cache=False
        for p in self.base.parameters():p.requires_grad=False
        if cfg.get('lora_rank',0):
            from peft import LoraConfig,get_peft_model,TaskType
            lora=LoraConfig(r=cfg['lora_rank'],lora_alpha=2*cfg['lora_rank'],lora_dropout=0.,
                            target_modules=cfg['lora_targets'],task_type=TaskType.FEATURE_EXTRACTION)
            self.base=get_peft_model(self.base,lora)
        c=self.base.config
        self.dim=c.hidden_size;self.layers=c.num_hidden_layers
        self.ff=getattr(c,'intermediate_size',4*self.dim)
        self.gated=getattr(c,'model_type','') in ('qwen3','qwen2','llama','mistral')
        if cfg.get('gradient_checkpointing',False):
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    def embed(self,ids):return self.base.get_input_embeddings()(ids)
    def forward(self,embeds,mask,cache=None,use_cache=False):
        if mask.shape[1]>self.max_length:raise ValueError('Context exceeds max_length; no truncation or silent cache eviction')
        nnew=embeds.shape[1]
        pos=(mask.long().cumsum(-1)-1).clamp_min(0)[:,-nnew:]
        dtype=self.base.get_input_embeddings().weight.dtype
        self.meter.add(len(embeds),nnew,self.dim,self.layers,self.ff,key_length=mask.shape[1],gated=self.gated)
        out=self.base(inputs_embeds=embeds.to(dtype),attention_mask=mask.long(),position_ids=pos,
                      past_key_values=cache,use_cache=use_cache,return_dict=True)
        return out.last_hidden_state.float(),out.past_key_values if use_cache else None


def cache_length(cache):
    if hasattr(cache,'get_seq_length'):return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2])


def tensor_storage_bytes(obj):
    visited=set();storages={}
    def walk(v):
        if id(v) in visited:return
        visited.add(id(v))
        if isinstance(v,torch.Tensor):
            storage=v.untyped_storage();storages[(str(v.device),storage.data_ptr())]=storage.nbytes()
        elif isinstance(v,dict):
            for item in v.values():walk(item)
        elif isinstance(v,(tuple,list)):
            for item in v:walk(item)
        elif hasattr(v,'__dict__'):walk(v.__dict__)
    walk(obj);return sum(storages.values())


class MemoryModel(nn.Module):
    def __init__(self,cfg,allow_download=False):
        super().__init__();self.cfg=cfg;self.meter=Meter()
        self.backbone=(TinyBackbone(cfg,self.meter) if cfg['backend']=='tiny' else HFBackbone(cfg,self.meter,allow_download))
        h=self.backbone.dim;d=cfg['state_dim'];r=cfg['rule_slots'];v=cfg['value_slots']
        require(r>=1 and v>=1, 'Memory slot counts must be positive')
        self.node_state=cfg.get('state_layout','latent_slots')=='node_predictions'
        if self.node_state:
            require(r==v==cfg['max_nodes'] and d>=3,'Node state needs two fixed max_nodes banks and at least three channels')
        self.rule_slots=nn.Parameter(torch.zeros(r,h) if self.node_state else torch.randn(r,h)/math.sqrt(h))
        self.value_slots=nn.Parameter(torch.zeros(v,h) if self.node_state else torch.randn(v,h)/math.sqrt(h))
        self.to_state=nn.Linear(h,d);self.from_state=nn.Linear(d,h)
        self.answer_head=nn.Linear(h,2)
        self.op_head=nn.Linear(h,len(OPS));self.parent1_head=nn.Linear(h,cfg['max_nodes']+1);self.parent2_head=nn.Linear(h,cfg['max_nodes']+1)

    @property
    def device(self):return self.rule_slots.device
    @property
    def slots(self):return self.cfg['rule_slots']+self.cfg['value_slots']

    def tokenize(self,texts):
        tok=self.backbone.tokenizer
        if isinstance(tok,DSLTokenizer):seqs=[tok.encode(t) for t in texts]
        else:seqs=[tok.encode(t,add_special_tokens=False) for t in texts]
        width=max(map(len,seqs))
        ids=torch.full((len(seqs),width),tok.pad_token_id,dtype=torch.long,device=self.device)
        mask=torch.zeros_like(ids,dtype=torch.bool)
        # Left padding plus cumulative positions makes output batch-padding invariant.
        for i,row in enumerate(seqs):ids[i,-len(row):]=torch.tensor(row,device=self.device);mask[i,-len(row):]=True
        return ids,mask

    def _encode_text(self,texts,slots,role):
        ids,mask=self.tokenize(texts);b=len(texts);s=slots.shape[0]
        embeds=torch.cat((self.backbone.embed(ids).float(),slots[None].expand(b,-1,-1)),1)
        mask=torch.cat((mask,torch.ones((b,s),device=self.device,dtype=torch.bool)),1)
        with self.meter.scope(role):hidden,_=self.backbone(embeds,mask)
        return self.to_state(hidden[:,-s:])

    def encode(self,programs,inputs):
        if self.node_state:
            return self._encode_nodes(programs,inputs)
        c=self._encode_text([p.text() for p in programs],self.rule_slots,'encode_rule')
        v=self._encode_text([context_text(p,x) for p,x in zip(programs,inputs)],self.value_slots,'encode_value')
        return torch.cat((c,v),1)

    def _encode_nodes(self,programs,inputs):
        """Precompute a fixed bank of learned probes, independent of any later query.

        No semantic oracle is used. Value channels 0:2 store model logits, not
        ground truth; remaining channels and rule slots store learned features.
        Every admitted method shares this encoder, capacity and read policy.
        """
        require(len(programs)==len(inputs) and bool(programs),'Malformed encoding batch')
        rules=[];values=[];limit=self.cfg['max_nodes'];batch=self.cfg.get('encode_query_batch',self.cfg['query_batch'])
        for p,x in zip(programs,inputs):
            require(p.n<=limit,'Program exceeds fixed state capacity')
            banks=[]
            for rule in (True,False):
                base=p.text() if rule else context_text(p,x)
                pieces=[]
                for start in range(0,p.n,batch):
                    ids,mask=self.tokenize([base+'\n'+('RULE' if rule else 'QUERY')+f' v{j}' for j in range(start,min(start+batch,p.n))])
                    with self.meter.scope('encode_rule_node' if rule else 'encode_value_node'):
                        hidden,_=self.backbone(self.backbone.embed(ids),mask)
                    bias=self.rule_slots if rule else self.value_slots
                    h=hidden[:,-1]+bias[start:start+len(ids)]
                    features=self.to_state(h)
                    if not rule:features=torch.cat((self.answer_head(h),features[:,2:]),-1)
                    pieces.append(features)
                features=torch.cat(pieces,0)
                banks.append(torch.cat((features,features.new_zeros((limit-p.n,features.shape[-1]))),0))
            rules.append(banks[0]);values.append(banks[1])
        return torch.cat((torch.stack(rules),torch.stack(values)),1)

    def _node_rows(self,state,queries,rule=False):
        require(state.ndim==3 and state.shape[1]==self.slots and state.shape[2]==self.cfg['state_dim'],'Malformed node state')
        require(queries.ndim==2 and queries.shape[0]==state.shape[0] and queries.dtype==torch.long,'Malformed node queries')
        require(bool(((queries>=0)&(queries<self.cfg['max_nodes'])).all()),'Query exceeds node capacity')
        bank=state[:,:self.cfg['rule_slots']] if rule else state[:,self.cfg['rule_slots']:]
        return bank.gather(1,queries[:,:,None].expand(-1,-1,bank.shape[-1]))

    def read_hidden(self,state,queries,rule=False):
        if self.node_state:
            role='rule_read' if rule else 'read';b,q=queries.shape
            self.meter.counts[role+'_calls']+=1;self.meter.counts[role+'_sequences']+=b*q
            self.meter.counts[role+'_forward_flops_estimate']+=2*b*q*self.cfg['state_dim']*self.backbone.dim
            return self.from_state(self._node_rows(state,queries,rule))
        # Each query begins from the same state. There is no returned updated state.
        b,q=queries.shape
        if rule:state=state[:,:self.cfg['rule_slots']]
        z=state[:,None].expand(-1,q,-1,-1).reshape(b*q,state.shape[1],state.shape[2])
        texts=[('RULE' if rule else 'QUERY')+f' v{int(i)}' for i in queries.detach().cpu().reshape(-1)]
        ids,mask=self.tokenize(texts)
        embeds=torch.cat((self.from_state(z).float(),self.backbone.embed(ids).float()),1)
        mask=torch.cat((torch.ones(z.shape[:2],device=self.device,dtype=torch.bool),mask),1)
        with self.meter.scope('rule_read' if rule else 'read'):hidden,_=self.backbone(embeds,mask)
        return hidden[:,-1].reshape(b,q,-1)

    def read(self,state,queries):
        if self.node_state:
            self.meter.counts['read_calls']+=1;self.meter.counts['read_sequences']+=queries.numel()
            self.meter.counts['read_state_queries']+=queries.numel()
            # Gathering two stored logits has no floating-point matrix arithmetic.
            self.meter.counts['read_forward_flops_estimate']+=0
            return self._node_rows(state,queries)[:,:,:2]
        return self.answer_head(self.read_hidden(state,queries))

    def reconstruct_rules(self,state,queries):
        h=self.read_hidden(state,queries,True)
        return self.op_head(h),self.parent1_head(h),self.parent2_head(h)

    def direct(self,contexts,queries):
        b,q=queries.shape
        text=[contexts[i]+f'\nQUERY v{int(j)}' for i in range(b) for j in queries[i].detach().cpu()]
        ids,mask=self.tokenize(text)
        with self.meter.scope('direct_read'):hidden,_=self.backbone(self.backbone.embed(ids),mask)
        h=hidden[:,-1].reshape(b,q,-1)
        if self.node_state:h=h+self.value_slots[queries]
        return self.answer_head(h)

    def start_context_cache(self,context):
        if not self.backbone.causal:raise ValueError('No KV reuse for bidirectional tiny backend')
        ids,mask=self.stream_tokenize([context],initial=True)
        with self.meter.scope('cache_prefill'):_,cache=self.backbone(self.backbone.embed(ids),mask,use_cache=True)
        return {'cache':cache,'length':ids.shape[1]}

    def append_context_cache(self,state,text):
        ids,_=self.stream_tokenize(['\n'+text]);n=ids.shape[1]
        mask=torch.ones((1,state['length']+n),device=self.device,dtype=torch.bool)
        with self.meter.scope('cache_update'):_,cache=self.backbone(self.backbone.embed(ids),mask,state['cache'],True)
        return {'cache':cache,'length':state['length']+n}

    def query_context_cache(self,state,query):
        return self.query_context_cache_many(state,[query])[0]

    def query_context_cache_many(self,state,queries):
        # DynamicCache can mutate in place; clone BEFORE executing a query.
        require(bool(queries), 'Empty cached query batch')
        cache=copy.deepcopy(state['cache'])
        batch=len(queries)
        if batch>1:
            if hasattr(cache,'batch_repeat_interleave'):cache.batch_repeat_interleave(batch)
            elif isinstance(cache,(tuple,list)):
                cache=tuple(tuple(t.repeat_interleave(batch,dim=0) for t in layer) for layer in cache)
            else:raise TypeError('Cache backend does not support matched query batching')
        ids,qmask=self.stream_tokenize([f'\nQUERY v{query}' for query in queries],final=True)
        mask=torch.cat((torch.ones((batch,state['length']),device=self.device,dtype=torch.bool),qmask),1)
        with self.meter.scope('cache_query'):hidden,_=self.backbone(self.backbone.embed(ids),mask,cache,True)
        require(cache_length(state['cache'])==state['length'], 'Read mutated persistent cache')
        h=hidden[:,-1]
        if self.node_state:h=h+self.value_slots[torch.tensor(queries,device=self.device)]
        return self.answer_head(h)

    def stream_tokenize(self,texts,initial=False,final=False):
        ids,mask=self.tokenize(texts)
        if not isinstance(self.backbone.tokenizer,DSLTokenizer):return ids,mask
        # A stream has one BOS and a query-ending EOS, never BOS/EOS between
        # appended fragments. HF tokenizers already use add_special_tokens=False.
        rows=[row[valid][0 if initial else 1:None if final else -1] for row,valid in zip(ids,mask)]
        width=max(row.numel() for row in rows)
        result=ids.new_full((len(rows),width),self.backbone.tokenizer.pad_token_id)
        valid=mask.new_zeros(result.shape)
        for i,row in enumerate(rows):result[i,-len(row):]=row;valid[i,-len(row):]=True
        return result,valid

    def freeze(self):
        self.eval()
        for p in self.parameters():p.requires_grad=False
        return self


class StateUpdater(nn.Module):
    """The ONLY inputs are stored tensors and an admitted edit instruction."""
    def __init__(self,cfg,meter):
        super().__init__();self.cfg=cfg;self.meter=meter
        d=cfg['state_dim'];m=cfg['rule_slots']+cfg['value_slots']
        self.index=nn.Embedding(cfg['max_nodes'],d);self.new=nn.Embedding(2,d);self.old=nn.Embedding(3,d)
        self.queries=nn.Parameter(torch.randn(m,d)/math.sqrt(d))
        self.position=nn.Parameter(torch.randn(2*m+3,d)/math.sqrt(d))
        layer=nn.TransformerEncoderLayer(d,cfg['update_heads'],4*d,dropout=0.,batch_first=True,norm_first=True)
        self.processor=nn.TransformerEncoder(layer,cfg['update_layers'],enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d);self.delta=nn.Linear(d,d);self.gate=nn.Linear(d,d)
        self.preserve=False

    def forward(self,state,index,new,old=None):
        if not isinstance(state,torch.Tensor) or state.ndim!=3:raise TypeError('State must be one bounded tensor')
        b,m,d=state.shape
        if old is None:old=torch.full_like(new,2) # 2 means absent, not the true old value.
        edits=torch.stack((self.index(index),self.new(new),self.old(old)),1)
        tokens=torch.cat((state,edits,self.queries[None].expand(b,-1,-1)),1)
        self.meter.add(b,len(tokens[0]),d,self.cfg['update_layers'],4*d)
        h=self.processor(tokens+self.position[None,:tokens.shape[1]])[:,-m:]
        h=self.norm(h)
        candidate=state+torch.sigmoid(self.gate(h))*self.delta(h)
        if self.preserve:
            r=self.cfg['rule_slots'];candidate=torch.cat((state[:,:r],candidate[:,r:]),1)
        return candidate


def trainable_state(model):
    keys={n for n,p in model.named_parameters() if p.requires_grad}
    return {n:v.detach().cpu() for n,v in model.state_dict().items() if n in keys}


def trainable_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CopyUpdater(nn.Module):
    def forward(self,state,index,new,old=None):return state
