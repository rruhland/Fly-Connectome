"""Learn a low left block in joint references with an optical wrist and pan cue."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.stats import qmc
from . import tt1385_low_starts as D, tt1375_rim_audit as R
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1386_low_block')
PLAN = ROOT/'protocol.json'
P = D.P
STATIC = [30.,0.,0.,0.]


def proposals():
    u = qmc.Sobol(d=4,scramble=True,seed=13861212).random_base2(6)
    return np.vstack([STATIC,qmc.scale(u,[19.,-.05,-.12,-.012],[39.,.26,.31,.050])])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (D,P,R,P.E,P.V)]
    files += [Path(__file__),R.rotary.MODEL,D.PLAN,D.DATA,D.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        candidates=proposals().tolist(),method='Static pose suggestion TT1375. Onset policy '
        'lowers shoulder and elbow together to public lower bounds. Use lateral '
        'crossing estimated on every valid image through +10 to aim the pan and '
        'wrist with TT1065. Practice four movement parameters, nominal pitch, '
        'pan lead, roll trim, and bend velocity through expected interception. '
        'TT1303 first seven only. Rank by legal awards with bonus for interior '
        'wins and small penalty for missing entirely. Also report best single '
        'case and candidate diversity. Disjoint TT1303 remainder and TT1280 '
        'including original successes. No removal of earlier wins. Historical '
        'camera and actual commanded reference history before onset, then '
        'own commands and target feedback without simulator readout. Verify '
        'any promising held gains in live cameras before promotion.',
        gate='Require at least three training wins, one held TT1303 win, '
        'two net saved on TT1280 with at most one prior win lost and at '
        'least one interior held win. Otherwise stop this specific rule.'))


class Block:
    """The control path needs the optical stream, current targets and public motor limits."""
    def __init__(self,coef,params):
        self.coeff = coef
        self.params = np.asarray(params).reshape(-1,4)
        self.crossing = None

    def step(self,j,x,ref,limits):
        stride,lo,hi = [a[:5] for a in limits]
        if j<=10 and x is not None and x[4]<-.85 and x[1]>-1.53:
            dt = (-1.53-x[1])/x[4]
            z = np.array([x[0]+x[3]*dt,j+60.*dt])
            self.crossing = z if self.crossing is None else .6*self.crossing+.4*z
        side,time = self.crossing
        angle,lead,trim,rate = self.params.T
        pan = np.arctan2(-np.clip(side,-.45,-.15),1.53+self.coeff[1,0])
        phi = np.radians(angle)
        bend = np.pi-np.arctan2(np.cos(pan)*np.cos(phi),np.sin(phi))
        roll = np.arccos(np.sin(pan)*np.cos(phi))-np.arctan2(*self.coeff[-2:,1][::-1])
        pitch = -bend-sum(lo[1:3])+rate*np.clip(j+3-time,-5.,4.)
        goal = np.broadcast_to(lo,(len(angle),5)).copy()
        goal[:,0],goal[:,3],goal[:,4] = pan+lead,pitch,roll+trim
        return np.clip((np.clip(goal,lo,hi)-ref[:,:5])/stride,-.8,.8)


def commands(m,arm,ticks,params):
    b = Block(arm.coef,params)
    ref = np.tile(ticks[0]['ref'][:5],(len(params),1))
    tape = np.zeros((len(params),32,5))
    for j in range(20):
        x = ticks[j]['x'] if j<=10 else None
        tape[:,j] = b.step(j,x,ref,m.limits)
        ref += tape[:,j]*m.limits[0][:5]
    return tape


def assess(a,sim,m,arm,r,c,params):
    pt = _read(Path(r['f']))['points'][r['j']]
    w = pt['windows'][r['k']]
    u = commands(m,arm,w['ticks'],params)
    c.restore(a)
    with P.V.referee(r['latch']):
        z = P.E.measure(sim,c.args,u)
    e = z['approach']
    hit = e[:,18]>0
    radii = np.linalg.norm(np.cross(e[:,1:4]-e[:,4:7],e[:,7:10]),axis=1)
    inside = hit&(radii<=.065)
    return dict(launch=r['launch'],panel=r['panel'],k=r['k'],group=r['group'],prior=r['paid'],
        paid=z['legal'].tolist(),touch=hit.tolist(),inside=inside.tolist(),
        radial_mm=np.where(hit,radii*1000,-1.).tolist(),exit=z['exit'][:,2:5].tolist())


def rank(rows):
    y,t,i = [np.array([r[k] for r in rows]) for k in ('paid','touch','inside')]
    scores = (y.astype(float)+.5*(y&i)-.06*(~t)).sum(0)
    return int(np.argmax(scores))


def stats(rows):
    paid,touch,inside = [np.array([r[k] for r in rows]) for k in ('paid','touch','inside')]
    prev = np.array([r['prior'] for r in rows])[:,None]
    return dict(n=len(rows),prior=int(prev.sum()),legal=paid.sum(0).tolist(),
        contact=touch.sum(0).tolist(),interior=inside.sum(0).tolist(),
        centered_wins=(inside&paid).sum(0).tolist(),lost=(~paid&prev).sum(0).tolist())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    arm = R.rotary.Arm()
    params = np.array(p['candidates'])
    rows = list(D.load(m))
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        train = [assess(a,sim,m,arm,r,c,params) for r,c in rows if r['group']=='train']
        idx = rank(train)
        other = [assess(a,sim,m,arm,r,c,params[[0,idx]]) for r,c in rows if r['group']!='train']
    assert not {r['launch'] for r in train}&{r['launch'] for r in other}
    first = stats(train)
    held,transfer = [stats([r for r in other if r['group']==g]) for g in ('held','transfer')]
    gate = (first['legal'][idx]>=3 and held['legal'][1]>=1 and
            transfer['legal'][1]>=transfer['prior']+2 and transfer['lost'][1]<=1 and
            transfer['centered_wins'][1]+held['centered_wins'][1]>0)
    summary = dict(idx=idx,selected=params[idx].tolist(),train=first['legal'][idx],
        center=first['centered_wins'][idx],static=first['legal'][0],max_legal=max(first['legal']),
        any_legal=sum(any(r['paid']) for r in train),held=held,transfer=transfer,passed=gate)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),training=train,other=other,
                                   stats=summary,cpu=process_time()-start))
    print(summary)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
