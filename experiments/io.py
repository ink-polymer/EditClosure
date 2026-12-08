"""Atomic records and provenance; completed run records are write-once."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager

import numpy as np
import torch
from .checks import require


@contextmanager
def seed_lock(path,shared=False,blocking=False):
    # Kernel locks release on crashes; the remaining file is not a stale lock.
    import fcntl
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'a+') as stream:
        mode=fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking:mode|=fcntl.LOCK_NB
        try:fcntl.flock(stream,mode)
        except BlockingIOError:raise RuntimeError(f'Another process owns this seed: {path}')
        try:
            if not shared:
                stream.seek(0);stream.truncate();stream.write(str(os.getpid()));stream.flush()
            yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def atomic_json(path,obj,replace=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not replace:raise FileExistsError(path)
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as stream:
            json.dump(obj,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        if replace:os.replace(temp,path)
        else:
            os.link(temp,path) # atomic no-clobber publication
            os.unlink(temp)
        sync_parent(path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def sync_parent(path):
    fd=os.open(Path(path).parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


@contextmanager
def atomic_binary(path,replace=True):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            yield stream
            stream.flush();os.fsync(stream.fileno())
        if replace:os.replace(temp,path)
        else:os.link(temp,path);os.unlink(temp)
        sync_parent(path)
    finally:
        if os.path.exists(temp):os.unlink(temp)


def atomic_torch(path,obj):
    with atomic_binary(path) as stream:torch.save(obj,stream)


def append_event(path,event):
    with open(path,'a') as stream:
        stream.write(json.dumps(event,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_checked_json(path, expected_sha256, error):
    """Check and decode the same bytes, even if the file is replaced later."""
    require(path.is_file(), error)
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, error)
    return json.loads(payload)


def source_manifest():
    root=Path(__file__).resolve().parent
    paths=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.txt','.md','.tex')
                 and not any(x in p.parts for x in ('.venv','runs','__pycache__'))
                 and not any(x.startswith('run_') for x in p.parts))
    return {str(p.relative_to(root)):sha(p) for p in paths}


def read_frozen_run(root):
    """Read-only input validation shared by resume, audit and quality CLI."""
    from .data import digest,validate_dataset
    root=Path(root)
    def read(name):
        path=root/name;require(path.is_file(),'Missing frozen input: '+name)
        return json.loads(path.read_text())
    manifest=read('manifest.json');cfg=manifest['config']
    require(read('config.json')==cfg,'Frozen config differs from manifest')
    snapshot=root/'source_snapshot.zip'
    if snapshot.is_file():
        try:
            with zipfile.ZipFile(snapshot) as archive:
                expected={'experiments/'+name:value for name,value in manifest['source_sha256'].items()}
                names=archive.namelist()
                require(len(names)==len(expected) and set(names)==set(expected),'Source snapshot file coverage mismatch')
                for name,value in expected.items():
                    require(hashlib.sha256(archive.read(name)).hexdigest()==value,'Source snapshot mismatch: '+name)
        except (zipfile.BadZipFile,KeyError,OSError) as exc:
            raise ValueError('Invalid source snapshot') from exc
        verification='immutable source snapshot'
    else:
        require(manifest.get('schema_version',1)<3 and manifest['source_sha256']==source_manifest(),'Missing matching source snapshot')
        verification='matching live source'
    integrity=read('data_integrity.json')
    data=read_checked_json(root/'data.json',integrity['file_sha256'],'Dataset file checksum mismatch')
    require(digest({k:v for k,v in data.items() if k!='sha256'})==data['sha256']==integrity.get('payload_sha256'),
            'Dataset payload checksum mismatch')
    require(data['data_seed']==cfg['data_seed'],'Dataset seed differs from frozen config')
    validate_dataset(cfg,data)
    return manifest,cfg,data,verification


def seed_all(seed,device='cpu'):
    """Seed host RNGs and, only when requested, the model's CUDA device."""
    device=torch.device(device)
    random.seed(seed);np.random.seed(seed%(2**32));torch.random.default_generator.manual_seed(seed)
    if device.type=='cuda':
        with torch.cuda.device(device):torch.cuda.manual_seed(seed)


def rng_state(device='cpu'):
    device=torch.device(device)
    result={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':[]}
    if device.type=='cuda':
        index=device.index if device.index is not None else torch.cuda.current_device()
        result.update(cuda=[torch.cuda.get_rng_state(device)],cuda_device=index)
    return result


def restore_rng(state,device='cpu'):
    device=torch.device(device);cuda_rng=None
    if device.type=='cuda':
        states=state['cuda'];require(isinstance(states,list) and bool(states),'Missing CUDA RNG state')
        if 'cuda_device' in state:
            require(type(state['cuda_device']) is int and state['cuda_device']>=0 and len(states)==1,'Invalid scoped CUDA RNG state')
            cuda_rng=states[0]
        else:
            # Legacy capsules captured every visible GPU, even for CPU runs.
            index=0 if len(states)==1 else device.index if device.index is not None else torch.cuda.current_device()
            require(0<=index<len(states),'Legacy CUDA RNG state does not cover the target device')
            cuda_rng=states[index]
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,device)


def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize(device)


def choose_device(requested):
    if requested=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested, but no CUDA device is available; refusing a silent CPU fallback')
    return torch.device(requested)


def versions():
    import importlib.metadata as md
    out={'python':sys.version,'torch':torch.__version__,'numpy':np.__version__}
    for name in ('transformers','peft','huggingface-hub','matplotlib'):
        try:out[name]=md.version(name)
        except md.PackageNotFoundError:out[name]=None
    return out
