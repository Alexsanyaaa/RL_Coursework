"""Atomic publication with bounded retries for Windows sharing/access conflicts."""
import json
import os
from pathlib import Path
import tempfile
import time


def replace_retry(source,target,timeout=5.):
    deadline=time.monotonic()+timeout
    delay=.01
    while True:
        try:
            os.replace(source,target)
            return
        except OSError as exc:
            if getattr(exc,'winerror',None) not in (5,32,33) or time.monotonic()>=deadline:
                raise
            time.sleep(min(delay,max(0,deadline-time.monotonic())))
            delay=min(.2,delay*2)


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=f'.{path.name}.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,default=str)
            f.flush();os.fsync(f.fileno())
        replace_retry(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_model(model,path):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(suffix='.zip',prefix='.model-',dir=path.parent)
    os.close(fd)
    try:
        model.save(tmp)
        replace_retry(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=f'.{path.name}.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as f:
            frame.to_csv(f,index=False)
            f.flush();os.fsync(f.fileno())
        replace_retry(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def install_checkpoint_io():
    # Module-local dependency injection, only in this trainer's processes.
    # Old experiments and the generic implementations on disk are unchanged.
    import train.checkpoints
    import portfolio_research.dispatch
    train.checkpoints.atomic_json=atomic_json
    portfolio_research.dispatch.atomic_json=atomic_json
