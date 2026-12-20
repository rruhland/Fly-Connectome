"""CL655. Credit changes in departure to changes in achieved joint motion."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import consequence_direction as pairs, fresh_motion as live
from .consequence_direction import history,prior,bridge,job,Follow,_read,digest

ROOT = Path('artifacts/cl655_velocity_lessons')
ROLES = ('rolling','untouched','learned','reverse','shuffle','unconditional')


def similarity(keys,query):
    d = (keys-query)/bridge.memory.SCALE
    cost = np.sum(d*d,axis=1)
    return np.exp(-.5*cost)


def lessons(keys,velocity,won):
    """Errors outside one local standard deviation of legal responses."""
    residual = np.zeros_like(velocity)
    for i in np.flatnonzero(~won):
        w = similarity(keys[won],keys[i])
        w /= w.sum()
        y = velocity[won]
        mean = w@y
        spread = np.sqrt(w@((y-mean)**2))
        delta = mean-velocity[i]
        residual[i] = np.sign(delta)*np.maximum(0.,abs(delta)-spread)
    return residual


def recordings(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    path = live.ROOT/'static/live-2.json.gz'
    reader = history.public
    files.update((path,live.ROOT/'results.json',body.MODEL,history.job.forecast.optics.gap.DATA))
    files.update(Path(m.__file__) for m in (history,history.job,body,reader,reader.optical,reader.optical.sensor))
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    arm,shift = body.Arm(),history.job.load_shift()
    stream = []
    seen = set()
    for g in d['games']:
        obs = [z for p in g['points'] for z in p['obs']]
        seen.update(p['card']['id'] for p in g['points'])
        for j,r in enumerate(g['requests']):
            if r['optics']['changes']:
                continue
            t = r['tick']
            v = reader.measure(arm,shift,obs[t:t+50])
            if v is not None:
                stream.append((np.r_[r['choice']['f'],r['choice']['key']],v,j<g['returns']))
    return seen,tuple(map(np.stack,zip(*stream)))


def inverse(dv):
    return np.linalg.solve(dv.T@dv+np.eye(3),dv.T)


class Readout(pairs.Readout):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.add(Path(__file__))
        rows = _read(history.ROOT/'results.json')['rows']
        idx,_,*rest = pairs.evidence(rows)
        self.groups = np.array([rows[i]['id'] for i in idx])
        self.dv = np.array([np.subtract(*(s['velocity'] for s in rows[i]['samples'][:2])) for i in idx])
        self.response = inverse(self.dv)
        self.broken = inverse(np.random.default_rng(655).permutation(self.dv))
        seen,(self.cues,v,self.won) = recordings(files)
        assert self.train.isdisjoint(seen)
        self.train.update(seen)
        self.correct = lessons(self.cues,v,self.won)

    def actors(self,key):
        actor = prior.Learned.actors(self,key)[1]
        ticks,base = map(np.stack,zip(*[(actor.t,actor.code),*actor.next]))
        split = np.searchsorted(ticks,round(key[2]*60),side='right')
        dx = np.stack(pairs.aligned(self.differences,self.duration,ticks[:split],ticks[split:]),axis=1)
        dx[:,:,1:] *= (self.ratio/key[2])[:,None,None,None]
        w = similarity(self.cues,key)
        delta = w@self.correct/(1.+w.sum())
        raw = np.stack((delta@self.response,-delta@self.response,delta@self.broken,
                        self.correct.mean(0)@self.response))
        weights = raw/np.maximum(1.,abs(raw).sum(1,keepdims=True))
        shift = np.einsum('ki,itdj->ktdj',weights,dx)
        return [Follow(self.stride,self.prior[0],values,ticks) for values in (base,*(base+shift))]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
