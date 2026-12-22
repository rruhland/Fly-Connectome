"""Local, profile-specific motor statistics. No poses, commands or timing state."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.continual.bounce_compete import Memory


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent,delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name,path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def identity(profile,learner):
    digest = sha256(b"CL694-PAN-v1")
    digest.update(profile.encode())
    for x in (learner.model.gram,learner.model.rhs,learner.stride):
        digest.update(np.asarray(x,dtype="<f8").tobytes())
    return digest.hexdigest()


def validate(memory):
    if (type(memory.updates) is not int or memory.updates < 0 or
            memory.count.dtype.kind not in "iu" or (memory.count < 0).any() or
            not all(np.isfinite(x).all() for x in vars(memory).values())):
        raise ValueError("Damaged motor checkpoint")


def write(path,key,memory):
    validate(memory)
    with atomic(path) as out:
        np.savez(out,key=key,**vars(memory))
    return memory


def read(path,key):
    if not path.exists():
        return None
    with np.load(path,allow_pickle=False) as data:
        if data["key"].item()!=key:
            raise ValueError("Motor checkpoint has a different alignment or table prior")
        memory = Memory(data["gram"],data["rhs"],data["evidence"],data["count"],
                        data["updates"].item())
    validate(memory)
    return memory


class Checkpoints:
    """Copy a completed fit on the control thread. Write at most one file at a time."""
    def __init__(self,path,key,*,committed=None):
        self.path,self.key = Path(path),key
        self.memory = read(self.path,key)
        self.committed = committed
        self.job = None
        self.due = -np.inf

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="motor-save")
        return self

    def finish(self):
        # Only publish a new generation after fsync and replacement succeeded.
        job,self.job = self.job,None
        self.memory = job.result()
        if self.committed is not None:
            self.committed(self.memory.updates)

    def update(self,learner,now,*,final=False):
        if self.job is not None:
            if not final and not self.job.done():
                return
            self.finish()
        if not final and now < self.due:
            return
        if learner.model.n > (self.memory.updates if self.memory else 0):
            self.job = self.pool.submit(write,self.path,self.key,learner.export())
            self.due = now+.25
            if final:
                self.finish()

    def __exit__(self,*args):
        self.pool.shutdown(wait=True)
        if self.job is not None:
            self.finish()
