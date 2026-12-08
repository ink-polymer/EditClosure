"""Public program text, private oracles, structural splits, and edit protocols."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from .checks import require

OPS = ('INPUT','COPY','NOT','AND','OR','XOR','ZERO','ONE')
ARITY = {'COPY':1,'NOT':1,'AND':2,'OR':2,'XOR':2,'ZERO':0,'ONE':0}


@dataclass(frozen=True)
class Program:
    roots: int
    rules: tuple[tuple[str, tuple[int,...]], ...]
    family: str = ''

    @property
    def n(self): return self.roots + len(self.rules)

    def validate(self):
        require(type(self.roots) is int and self.roots >= 2, 'At least two integer roots are required')
        for i,(op,pa) in enumerate(self.rules,self.roots):
            require(op in ARITY and len(pa)==ARITY[op], 'Invalid operator/arity')
            require(all(type(p) is int and 0<=p<i for p in pa), 'Non-topological/noninteger parent')
        return self

    def text(self):
        lines=['PROGRAM']+[f'v{i} INPUT' for i in range(self.roots)]
        for i,(op,pa) in enumerate(self.rules,self.roots):
            lines.append(' '.join([f'v{i}',op]+[f'v{p}' for p in pa]))
        return '\n'.join(lines)

    def public(self):
        return {'roots':self.roots,'rules':[[op,list(pa)] for op,pa in self.rules],'family':self.family}

    @classmethod
    def from_dict(cls,obj):
        return cls(obj['roots'],tuple((op,tuple(pa)) for op,pa in obj['rules']),obj.get('family','')).validate()

    def template_hash(self):
        """Isomorphism-invariant WL filter, not a complete isomorphism classifier.

        Isomorphic op-labelled graphs have the same fingerprint; disjoint hashes
        therefore conservatively exclude such overlaps. Collisions exclude extra
        graphs. Root and variable names are deliberately not used.
        """
        children=[[] for _ in range(self.n)]
        labels=['INPUT']*self.roots+[op for op,_ in self.rules]
        parents=[()]*self.roots+[pa for _,pa in self.rules]
        for i,pa in enumerate(parents):
            for p in pa: children[p].append(i)
        for _ in range(6):
            labels=[digest([labels[i],sorted(labels[p] for p in parents[i]),
                            sorted(labels[c] for c in children[i])]) for i in range(self.n)]
        return digest([self.roots,self.n,sorted(labels)])

    def has_internal_diamond(self):
        children=[set() for _ in range(self.n)]
        for i,(_,pa) in enumerate(self.rules,self.roots):
            for p in pa: children[p].add(i)
        for u in range(self.roots,self.n):
            for a in children[u]:
                for b in children[u]:
                    if a!=b and children[a]&children[b]: return True
        return False

    def reachable(self,j):
        seen={j}
        for i,(_,pa) in enumerate(self.rules,self.roots):
            if any(p in seen for p in pa): seen.add(i)
        return seen


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def evaluate(p,x):
    require(len(x)==p.roots and all(v in (0,1) for v in x), 'Invalid root assignments')
    v=list(x)
    for op,pa in p.rules:
        a=[v[j] for j in pa]
        if op=='COPY': out=a[0]
        elif op=='NOT': out=1-a[0]
        elif op=='AND': out=a[0]&a[1]
        elif op=='OR': out=a[0]|a[1]
        elif op=='XOR': out=a[0]^a[1]
        elif op=='ZERO': out=0
        elif op=='ONE': out=1
        else: raise ValueError(op)
        v.append(out)
    return v


def values_text(x):
    return 'VALUES\n'+' '.join(f'v{i} B{b}' for i,b in enumerate(x))


def context_text(p,x): return p.text()+'\n'+values_text(x)


def edit_text(j,b,old=None):
    return f'SET v{j} B{b}'+('' if old is None else f' OLD B{old}')


def apply_edit(x,j,b):
    out=list(x); out[j]=b; return out


def generate_program(rng,n,roots,family):
    rules=[]
    def append(op,pa=()):
        idx=roots+len(rules);rules.append((op,tuple(pa)));return idx
    if family not in ('chains','fanout','diamonds'):raise ValueError(family)
    # Same operator-block distribution across conditions; wiring changes.
    while len(rules)+4 <= n-roots:
        base=rng.randrange(roots) if not rules or family=='fanout' else roots+len(rules)-1
        u=append('COPY',(base,))
        unary=rng.choice(('NOT','COPY'));op_b=rng.choice(('AND','OR','XOR'));op_m=rng.choice(('AND','OR','XOR'))
        if family=='diamonds':
            a=append(unary,(u,));b=append(op_b,(u,rng.randrange(roots)));append(op_m,(a,b))
        elif family=='chains':
            a=append(unary,(u,));b=append(op_b,(a,rng.randrange(roots)));append(op_m,(b,rng.randrange(roots)))
        else:
            append(unary,(rng.randrange(roots),));append(op_b,tuple(rng.randrange(roots) for _ in range(2)))
            append(op_m,tuple(rng.randrange(roots) for _ in range(2)))
    previous=None
    while roots+len(rules)<n:
        i=roots+len(rules)
        op=rng.choice(('COPY','NOT','AND','OR','XOR','ZERO','ONE'))
        arity=ARITY[op]
        if family in ('chains','diamonds'):
            # Each internal chain node has at most one internal successor.
            first=rng.randrange(roots) if previous is None or rng.random()<.2 else previous
            pa=((first,rng.randrange(roots)) if arity==2 else (first,))[:arity]
        elif family=='fanout':
            pa=tuple(rng.randrange(roots) for _ in range(arity))
        else: raise ValueError(family)
        previous=append(op,pa)
    p=Program(roots,tuple(rules),family).validate()
    require(p.has_internal_diamond() == (family=='diamonds'), 'Generated structure violates family')
    return p


def build_data(cfg,path:Path):
    """Split templates BEFORE sampling assignments, edits or questions."""
    rng=random.Random(cfg['data_seed'])
    d=cfg['data']; seen=set(); splits={}
    definitions=[('train',d['train_programs'],d['train_sizes'],False),
                 ('validation',d['validation_programs'],d['train_sizes'],False),
                 ('id',d['test_programs'],d['train_sizes'],False),
                 ('structure',d['test_programs'],d['train_sizes'],True),
                 ('size',d['test_programs'],d['test_sizes'],False),
                 ('joint',d['test_programs'],d['test_sizes'],True)]
    for split,count,sizes,ood in definitions:
        entries=[];attempt=0
        while len(entries)<count:
            attempt+=1
            if attempt>max(10000,count*300): raise RuntimeError('Too few distinct templates; enlarge graph space')
            family='diamonds' if ood else rng.choice(('chains','fanout'))
            p=generate_program(rng,rng.choice(sizes),d['roots'],family)
            key=p.template_hash()
            if key in seen: continue
            seen.add(key)
            entries.append({'id':key,'program':p.public(),'internal_diamond':p.has_internal_diamond()})
        splits[split]=entries
    payload={'data_seed':cfg['data_seed'],'splits':splits,
             'split_unit':'op-labelled program template before assignments',
             'fingerprint':'six-round bidirectional WL invariant with multiplicity; conservative exclusion, not a complete canonical labeling',
             'structural_shift':'internal fork/reconvergence diamonds absent from training/ID/size and present in structure/joint'}
    payload['sha256']=digest(payload)
    path.write_text(json.dumps(payload,indent=2)+'\n')
    return payload


def validate_dataset(cfg,data):
    """Hashes establish byte integrity; this establishes the declared split protocol."""
    d=cfg['data'];splits=data.get('splits')
    names={'train','validation','id','structure','size','joint'}
    require(isinstance(splits,dict) and set(splits)==names,'Dataset split coverage mismatch')
    seen=set()
    for split,entries in splits.items():
        count=d[split+'_programs'] if split in ('train','validation') else d['test_programs']
        require(type(count) is int and count>0 and isinstance(entries,list) and len(entries)==count,'Dataset split count mismatch: '+split)
        sizes=d['test_sizes'] if split in ('size','joint') else d['train_sizes']
        ood=split in ('structure','joint')
        for entry in entries:
            p=Program.from_dict(entry['program'])
            require(p.roots==d['roots'] and p.n in sizes and p.n<=cfg['model']['max_nodes'],'Dataset program size/root mismatch')
            require(p.family in (('diamonds',) if ood else ('chains','fanout')),'Dataset family mismatch')
            require(entry.get('internal_diamond') is ood and p.has_internal_diamond()==ood,'Dataset structural split mismatch')
            key=p.template_hash()
            require(entry['id']==key,'Dataset program fingerprint mismatch')
            require(key not in seen,'Dataset has overlapping templates')
            seen.add(key)


def sample_case(entry,rng,horizon=1,protocol='new_only',schedule='random'):
    p=Program.from_dict(entry['program'])
    x=[rng.randrange(2) for _ in range(p.roots)]
    current=list(x); edits=[]; initial=list(x)
    for t in range(horizon):
        j=rng.randrange(p.roots); b=rng.randrange(2)
        if protocol=='flip_only': b=1-current[j]
        elif schedule=='no_op': b=current[j]
        elif schedule=='repeat' and t%2==1: j,b=edits[-1]['index'],edits[-1]['new']
        elif schedule=='restore' and t%2==1: j,b=edits[-1]['index'],edits[-1]['old_private']
        elif schedule=='overwrite' and t%2==1: j,b=edits[-1]['index'],1-edits[-1]['new']
        edit={'index':j,'new':b,'old_private':current[j]}
        if protocol=='old_new': edit['old_public']=current[j]
        edits.append(edit);current[j]=b
    return {'program':p,'program_id':entry['id'],'initial':initial,'edits':edits,'protocol':protocol,'schedule':schedule}


def rule_targets(p,node,max_nodes):
    if node<p.roots:return OPS.index('INPUT'),max_nodes,max_nodes
    op,pa=p.rules[node-p.roots]
    padded=list(pa)+[max_nodes]*2
    return OPS.index(op),padded[0],padded[1]
