"""CL873. Common-input covariance learned from observed encoder differences."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rebound_power as experience, desk_return as table

ROOT = Path('artifacts/cl873_equal_action')
STATE = ROOT/'state.json.gz'
PLANT = Path('scripts/continual/recall_plant.cjs')
ROLES = ('paired','shift','isotropic','precision')
AXES = (1,2,4,5)
STEP = 360/4096


def executions(rows):
    """Simulator only. Only issued commands and returned encoders leave the replay."""
    u = [[t['issued'] for t in r['prefix']['prep']+r['trace']] for r in rows]
    data = ''.join(json.dumps(t)+'\n' for t in u)
    records = []
    for mode in ('original','alternate'):
        p = subprocess.run(['node',str(PLANT),mode],input=data,text=True,capture_output=True,check=True)
        outputs = [json.loads(line) for line in p.stdout.splitlines()]
        assert len(outputs)==len(rows)
        for sign in ('quiet','plus','minus'):
            q = np.asarray([r[sign] for r in outputs])[:,:,1:4]
            records.append(np.floor(q/STEP+.5))
    seen = np.stack(records,axis=1)
    # Check actual archived reads against one of the six executions without giving
    # training a mapping from responses to body or simulator labels.
    for r,x in zip(rows,seen,strict=True):
        actual = np.array([t['encoder'] for t in r['prefix']['prep']+r['trace']])
        assert np.any(np.all(x*STEP==actual,axis=(1,2)))
    return np.asarray(u)[:,:,1:4],seen


def penalty(u,counts,n,shift=False):
    """Expected prediction change due to variation at fixed reference history."""
    ref = np.pad(u[:,:-1],((0,0),(1,0),(0,0)))[:,None]/STEP
    q = counts/10
    state = np.stack((q-ref/10,np.diff(q,axis=2,prepend=q[:,:,:1])),axis=-1)
    state -= state.mean(axis=1,keepdims=True)
    ends = np.roll(state,1,axis=1) if shift else state
    gram = np.zeros((n,8,8))
    for h in range(1,n+1):
        x = np.concatenate((ends[:,:,h:],state[:,:,:-h]),axis=-1).reshape(-1,4)
        gram[h-1][np.ix_(AXES,AXES)] = x.T@x*(len(q)/len(x))
    return gram


def acquire():
    original = json.loads(gzip.decompress(table.ORIGINAL.read_bytes()))
    src = experience.ROOT/'results.json'
    for d in (original['pins'],json.loads(src.read_text())['hashes']):
        assert all(sha256(Path(p).read_bytes()).hexdigest()==v for p,v in d.items())
    files = [table.ORIGINAL,src,PLANT,Path(__file__),ROOT/'PROTOCOL.md',
             Path(table.job.__file__),Path('scripts/continual/recorded_motion.cjs'),
             *[experience.path(g) for g in experience.room.ROOMS]]
    rows = [r for g in experience.room.ROOMS for r in experience.sim.play.read(experience.path(g))
            if r['role']=='carry']
    assert [r['seed'] for r in rows]==list(range(86901,86929))
    u,q = executions(rows)
    g,b = map(np.asarray,original['roles']['baseline'])
    c = np.linalg.solve(g,b[...,None])[...,0]
    z = penalty(u,q,len(g))
    shift = penalty(u,q,len(g),True)
    iso = np.zeros_like(z)
    iso[:,AXES,AXES] = np.trace(z,axis1=1,axis2=2)[:,None]/4
    arms = dict(paired=(g+z,b),shift=(g+shift,b),isotropic=(g+iso,b),
                precision=(g+z,b+(z@c[...,None])[...,0]))
    return dict(roles={k:[a.tolist() for a in pair] for k,pair in arms.items()},
                ids=original['ids'],shape=list(q.shape),trace=np.trace(z,axis1=1,axis2=2).tolist(),
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    start = process_time()
    slot = int(sys.argv[1])
    if slot==-1:
        data = acquire()
        data['cpu'] = process_time()-start
        STATE.write_bytes(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))
        print(data['shape'],data['trace'][:5],data['cpu'])
    else:
        with patch.multiple(table.job,ROOT=ROOT,STATE=STATE,ROLES=ROLES):
            table.job.run(slot)
