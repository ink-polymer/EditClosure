"""A checkpointed pause is distinct from an execution failure."""
import os
import time
from pathlib import Path
from .checks import require
from .io import atomic_json,sha

PAUSE_EXIT_CODE=75


class CheckpointedStop(InterruptedError):
    def __init__(self,stage,artifact=None,step=None):
        super().__init__(f'User STOP requested during {stage}')
        self.stage=stage;self.artifact=Path(artifact) if artifact else None;self.step=step


def publish_pause(root,exc):
    root=Path(root)
    require((root/'STOP').exists(), 'Pause exit without a user STOP marker')
    artifact=exc.artifact
    require(exc.step is None or (type(exc.step) is int and exc.step>0 and artifact is not None),'Invalid pause training progress')
    require(artifact is None or (artifact.is_file() and artifact.resolve().is_relative_to(root.resolve())), 'Pause checkpoint missing/outside run')
    record={'state':'paused','reason':'STOP','stage':exc.stage,'step':exc.step,
            'invocation_id':os.environ.get('EXPERIMENT_INVOCATION_ID','direct'),
            'pid':os.getpid(),'time_unix':time.time(),'run':str(root.resolve()),
            'artifact':str(artifact.resolve()) if artifact else None,
            'artifact_sha256':sha(artifact) if artifact else None}
    atomic_json(root/'pause_receipt.json',record,replace=True)
    return record


def verify_pause(root,receipt,invocation_id,pid):
    root=Path(root).resolve()
    require((root/'STOP').exists(), 'Missing STOP marker')
    require(receipt.get('state')=='paused' and receipt.get('reason')=='STOP', 'Invalid pause receipt')
    require(receipt.get('invocation_id')==invocation_id and receipt.get('pid')==pid, 'Stale pause receipt')
    require(receipt.get('run')==str(root), 'Pause receipt belongs to another run')
    step=receipt.get('step')
    require(step is None or (type(step) is int and step>0),'Invalid pause training progress')
    if receipt.get('artifact'):
        path=Path(receipt['artifact']).resolve()
        require(path.is_relative_to(root) and path.is_file() and sha(path)==receipt['artifact_sha256'], 'Pause artifact mismatch')
    elif receipt.get('step'):
        raise ValueError('Training progress reported without a checkpoint')
