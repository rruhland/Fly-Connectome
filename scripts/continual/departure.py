"""CL730. Reconstruct the measured trajectory and account for horizontal flight."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import motion_credit as credit, recorded_motion as shake, exposure_play as play
from .exposure_score import active

ROOT = Path('artifacts/cl730_departure')


class Account(play.desk.World):
    """Evaluator only. Preserve the original movement integrator unchanged."""
    def __init__(self, *args):
        super().__init__(*args)
        self.initial = self.velocity.copy()
        self.events = []
        self.shift = np.zeros(2)

    def move(self, dt, gravity, previous, current, t):
        count = len(self.hits)
        v = self.velocity[:2].copy()
        xy = self.ball[:2]+dt*v
        super().move(dt,gravity,previous,current,t)
        if self.end!='edge' and count==len(self.hits):
            return
        face = self.rig.face(current)
        n = current.rotation[:,2]
        gap = (self.ball-face)@n
        tangent = self.ball-face-gap*n
        tilt = -n[:2]*gap
        dv = self.velocity[:2]-v
        impulses = [np.asarray(e['dv'])*(t-e['t']) for e in self.events]
        push = sum(impulses,np.zeros(2))
        launch = self.start[:2]+self.initial[:2]*t
        self.shift += self.ball[:2]-xy
        projection = launch+push+self.shift-face[:2]+tilt
        assert np.linalg.norm(tangent[:2]-projection)<1.e-10
        if self.end=='edge':
            assert np.linalg.norm(tangent)>.076
        else:
            assert abs(self.hits[-1]['radius']-np.linalg.norm(tangent))<1.e-10
        self.events.append(dict(t=t,miss=self.end=='edge',before=v.tolist(),dv=dv.tolist(),
                                normal=n.tolist(),offset=tangent.tolist(),launch=launch.tolist(),
                                push=push.tolist(),impulses=[p.tolist() for p in impulses],
                                drift=(self.initial[:2]*t).tolist(),shift=self.shift.tolist(),
                                face=face[:2].tolist(),tilt=tilt.tolist()))


def slope(trace):
    # Side camera only. Retain the same discontinuity and window as CL718.
    window = []
    for r in trace:
        for p in r['obs']['samples']:
            if p is None:
                continue
            if window and (p['t']-window[-1]['t']>.085 or p['vz']-window[-1]['vz']>.65):
                window = []
            window = window[-5:]+[p]
        if r['effect']['label']:
            assert len(window)>=3
            x = np.array([p['t'] for p in window])
            assert max(x)<=r['i']/30+.5+1.e-8
            x -= x.mean()
            yield dict(at=r['i']/30,t=r['estimate']-.5,slope=float(x@[p['y'] for p in window]/(x@x)))


def replay(row,step):
    world = Account(play.rig_for(row['mode'],row['flex'])[0],row['seed'],'drop')
    world.flex.omega *= 1.27 if row.get('swap') else 1.
    for r in row['trace']:
        command = step(row['role'] if r['i']==-15 else None,r['obs'])
        world.advance(r['i'],command.pop('steps'))
        assert all(r[k]==v for k,v in command.items())
    assert row['contacts']==world.hits and row['end']==world.end
    predictions = []
    for p in slope(row['trace']):
        # Assess against the next actual crossing. Do not jump over a
        # difficult outcome to pair a prediction with a closer time.
        j = next((i for i,e in enumerate(world.events) if e['t']>p['at']),None)
        predictions.append(dict(p,index=j))
    return dict(seed=row['seed'],role=row['role'],flex=row['flex'],mode=row['mode'],
                sign=row.get('sign'),swap=row.get('swap'),end=world.end,
                active=[bool(active(h)) for h in world.hits],events=world.events,predictions=predictions)


def run(i):
    start = process_time()
    rows,hashes = [],{}
    for study,name,field in [(credit,'motion_credit','swap'),(shake,'recorded_motion','sign')]:
        path = study.ROOT/f'part-{i}.json.gz'
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
        with play.engine(name) as engine:
            for row in play.read(path):
                rows.append(replay(row,study.exchange(engine,row[field])))
    play.save(ROOT/f'part-{i}.json.gz',dict(rows=rows,hashes=hashes))
    print(i,process_time()-start,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
