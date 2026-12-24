"""CL800. A static blade's apparent slope against gravity from unlabelled flight."""
from hashlib import sha256
import json
from math import atan, degrees
from pathlib import Path
from statistics import mean, median
from time import process_time
import numpy as np
from . import unseen_mount as panel

ROOT=Path('artifacts/cl800_visual_level')
sim=panel.sim
CLOCKS=('before','grant','first','after','single','previous','image','known','level')


def ellipse(shape):
    """Angle of the long axis, positive down the image toward the tip."""
    vals,vecs=np.linalg.eigh(shape)
    x,y=vecs[:,-1]
    if vals[0]<=0 or abs(x)<1.e-8:
        return None
    return degrees(atan(y/x))


def stationary(r,engine=None):
    if engine is None:
        with sim.play.engine('settling_cross') as replay:
            return stationary(r,replay)
    from .desk_marks import black_face
    rig,sensor=sim.motor.prior.rig_for(r['mode'],r['flex'])
    stream=sim.play.desk.optics.Stream(rig,sensor,False,r['seed'])
    angles=[]
    with panel.mount(r['angle'],r['level']):
        w=sim.play.desk.World(rig,r['seed'],'drop')
        for i in range(-15,0):
            header=dict(swap=r['swap'],sign=r['sign'],repeat=True) if i==-15 else None
            w.advance(i,engine(header,[0.]*5)['steps'])
        for d in r['detections'][:5]:
            t=d['gate']['stamp']
            assert t<0 and not d['gate']['verified']
            im=stream.image(t,w.sample)
            stream.index+=1
            center,shape=black_face(im)
            if center is None:
                assert not d['face']
                continue
            assert [*center,float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))]==d['face']
            angle=ellipse(shape)
            if angle is not None:
                angles.append(angle)
    return median(angles) if angles else None


def contribution(points):
    if len(points)<5:
        return np.zeros(2)
    t,u,v=np.asarray(points).T
    t=t-t.mean()
    assert t@t>0
    a=u-u.mean()-t*((u@t)/(t@t))
    b=v-v.mean()-t*((v@t)/(t@t))
    return np.array([a@b,b@b])


class Vertical:
    """State passed to a new drop consists only of the two pooled moments."""
    def __init__(self,memory=(0.,0.)):
        self.past=np.asarray(memory,dtype=float)
        self.completed=np.zeros(2)
        self.arc=[]
        self.prev=None

    def receive(self,p):
        old=self.prev
        self.prev=p
        if p is None or (old and (p['t']-old['t']>.085 or p['vz']-old['vz']>.65)):
            self.completed+=contribution(self.arc)
            self.arc.clear()
        if p:
            if old:
                assert old['t']<p['t']
            self.arc.append((p['t'],p['y'],p['z']))

    def save(self):
        return (self.past+self.completed+contribution(self.arc)).tolist()

    def read(self,angle,*,single=False):
        cross,var=self.completed+contribution(self.arc)+(0 if single else self.past)
        if angle is None or var<=1.e-8:
            return None
        # y is positive right. z is positive UP in the optical observation.
        return float(angle-degrees(atan(cross/var)))


def observe(trace,angle,memory,previous):
    state=Vertical(memory)
    est=dict(before=state.read(angle),grant=None,first=None)
    granted=False
    for t in trace:
        for p in t['obs']['samples']:
            if p:
                assert p['t']<=(t['i']+15)/30+1.e-8
            state.receive(p)
        if not granted and t['obs']['allowed']:
            granted=True
            est['grant']=state.read(angle)
        if t['effect']['n']==1 and t['effect']['label']:
            est['first']=state.read(angle)
    est.update(after=state.read(angle),single=state.read(angle,single=True),previous=previous,
               image=angle,level=0.)
    return est,state.save()


def stream(group):
    source=json.loads((panel.ROOT/'results.json').read_text())['hashes']
    records={}
    for angle in panel.ANGLES:
        path=panel.path(angle,group)
        assert sha256(path.read_bytes()).hexdigest()==source[str(path)]
        records[angle]=sim.play.read(path)
    memory=[0.,0.]
    previous=None
    for j in range(9):
        angle=panel.ANGLES[(j+j//3+group)%3]
        r=records[angle][j//3]
        assert angle==r['angle'] and r['level'] is not None
        visual=stationary(r)
        est,memory=observe(r['trace'],visual,memory,previous)
        previous=est['after']
        # Evaluator-only comparison with known camera roll.
        est['known']=None if visual is None else visual+6.
        yield dict(group=group,j=j,seed=r['seed'],mode=r['mode'],angle=angle,
                   estimates=est,memory=memory)


def summary(rows):
    def metric(k):
        vals=[r['estimates'][k] for r in rows]
        errors=[abs((v or 0.)-r['angle']) for r,v in zip(rows,vals,strict=True)]
        return dict(available=sum(v is not None for v in vals),mean=mean(errors),median=median(errors),
                    within=sum(e<=1 for e in errors),worst=max(errors))
    return dict(n=len(rows),**{k:metric(k) for k in CLOCKS})


def report():
    rows=[r for i in range(4) for r in stream(i)]
    later=[r for r in rows if r['j']]
    scores=dict(all=summary(rows),initial=summary([r for r in rows if not r['j']]),later=summary(later))
    for field,values in [('group',range(4)),('mode',['roll','slow']),('angle',panel.ANGLES)]:
        for value in values:
            scores[str(field)+str(value)]=summary([r for r in later if r[field]==value])
    p=scores['later']
    a=p['before']
    def good(g):
        return g['before']['mean']<=g['level']['mean']
    passed=(a['mean']<=.5*p['level']['mean'] and a['within']>=.75*p['n']
            and a['mean']<p['previous']['mean'] and all(good(scores['group'+str(j)]) for j in range(4)))
    return dict(passed=passed,scores=scores,rows=rows)


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    data=report()
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for k,v in data['scores'].items():
        print(k,v['n'],*(round(v[m]['mean'],3) for m in CLOCKS),v['before']['within'])
    print('Advance',data['passed'],'CPU',process_time()-start)
