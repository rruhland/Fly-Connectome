"""CL673. Read effects learned from distinct menus of actual movements."""
from pathlib import Path
import sys
from copy import copy
from unittest.mock import patch
import numpy as np
from . import follow_motion as prior,mode_feedback as pool
from .follow_motion import bridge,job,Follow,codes

ROOT = Path('artifacts/cl673_expanded_effects')
ROLES = ('rolling','untouched','dense','stable','expanded','only','paired','rotated')


def effects(row,j,ref,limits):
    n = row['steps'][j]
    if n<=round(row['key'][2]*60):
        return None
    u = np.array(row['u'][j][:n])
    q = np.array(row['q'][j][:n])
    r = bridge.references(u[:-1],ref,limits)
    out = np.zeros((bridge.H+1,4,5))
    out[:n] = codes(r,bridge.history(q,u,r,limits[0]),limits[0],np.arange(n))
    out[n:,0] = out[n-1,0]
    return out


def examples(files,limits):
    files.update((Path(__file__),Path(pool.__file__),Path(pool.panel.__file__)))
    for slot in range(4):
        src = pool.ROOT/f'case-{slot}.json.gz'
        files.add(src)
        d = job.worker._read(src)
        assert all(job.digest(k)==v for k,v in d['pins'].items())
        for row,case in zip(d['rows'],pool.panel.cases(slot,files),strict=True):
            _,p,t,j,r,_ = case
            assert (row['id'],row['leg'])==(p['card']['id'],j)
            ref = p['obs'][t][3][:5]
            read = lambda index:effects(row,index,ref,limits)
            stable = np.array(row['awards']).all(1)
            index = next((int(k) for k in np.flatnonzero(stable) if row['steps'][k]>round(row['key'][2]*60)),None)
            default = read(1)
            best = read(index) if index is not None else None
            change = np.zeros((bridge.H+1,4,5))
            if default is not None and best is not None and not stable[1]:
                change = best-default
            yield row['id'],row['key'],read(0),read(0) if stable[0] else None,best,change


def states(actor):
    return tuple(map(np.stack,zip(*[(actor.t,actor.code),*actor.next])))


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        records = list(examples(files,limits))
        assert len(records)==188
        self.train = {r['id'] for r in bridge.load(files)}|{r[0] for r in records}
        self.models = []
        for k,keep in ((2,True),(3,True),(4,True),(4,False),(5,False),(5,False)):
            m = copy(self)
            x,y = map(np.stack,zip(*[(r[1],r[k]) for r in records if r[k] is not None]))
            if len(self.models)==5:
                y = np.roll(y,len(x)//2,axis=0)
            m.keys = np.concatenate((self.keys,x)) if keep else x
            m.effects = np.concatenate((self.effects,y)) if keep else y
            m.durations = np.rint(m.keys[:,2]*60).astype(int)
            self.models.append(m)

    def actors(self,key):
        original = super().actors(key)[1]
        ticks,base = states(original)
        actors = [Follow(self.stride,self.prior[0],base,ticks)]
        for i,m in enumerate(self.models):
            _,values = states(prior.Learned.actors(m,key)[1])
            actors.append(Follow(self.stride,self.prior[0],values if i<4 else base+values,ticks))
        return actors


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
