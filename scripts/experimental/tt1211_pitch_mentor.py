"""Learn the face inclination of successful fast returns and a bounded drive response."""
from pathlib import Path
import sys

import numpy as np

from . import tt1210_rapid_onset as R, tt1000_velocity_practice as B
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1211_pitch_mentor')
PLAN = ROOT/'protocol.json'
POLICY = ROOT/'readout.json'
RANGE = (('tt957_mixed_practice','early'),('tt994_mixed_reflex','prior'),
         ('tt934_early_games','early'),('tt919_combined_skills','combined'))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(R.__file__),Path(B.K.__file__),Path(B.K.H.__file__),
             Path(B.K.O.__file__),B.K.O.MAP,B.K.S.MODEL,B.V.P.RESPONSE,R.PLAN]
    paths = []
    for directory,role in RANGE:
        base = ROOT.parent/directory
        summary = base/f'{role}.json'
        files.append(summary)
        for h,f in zip(_read(summary)['files'],sorted(base.glob(f'{role}-*.json.gz')),strict=True):
            assert _hash(f)==h
            paths.append(str(f))
            files.append(f)
    _write(PLAN,dict(paths=paths,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use historical TT919, TT934, TT957 and TT994 fast successful strokes. '
        'Keep ordinary and wing with a usable public +8 post-bounce sighting. '
        'From the original movement estimate face angle and outgoing y velocity at '
        'contact with TT689 and TT395. Learn the median face tilt among successful '
        'returns with actual separation y speed >=2.8 m/s and a lower quartile '
        'of forecast speed as the intervention threshold. Actual separation is '
        'used by the training teacher only. Never use TT1189 or TT1187 as examples. '
        'At +8, use public forecast of one movement, one damped inverse of the '
        'local learned joint-to-paddle map and the learned drive impulse, '
        'prioritizing a reduction of excess upward angle while retaining '
        'predicted center, lateral angle and motion. Add to the ordinary '
        'unclipped drive for up to ten controls, no onset change or search.',
        gate='Require 30 or more reference strokes and at least 20 with adequate '
        'separation speed. Keep the lower output threshold fixed on the pilot.'))


def raw(move,j):
    if move.slow or (move.choice or {}).get('early'):
        return None
    if move.route and move.route['use']:
        return move.block[j-move.start:]
    return move.d[j:]


def anticipate(m,x,q,prev,ref,d):
    if d is None or len(d)<10 or x is None or x[4]>-3.45 or x[5]<-.25:
        return None
    s = B.K.T.B.body(q,prev,ref)[None]
    path = B.K.anticipate(s,d[:10][None],m.limits,m.actor.gain,m.motor)[0]
    poses = m.mapper.predict(path)
    z = B.K.strike(np.array(x)[None],poses[None])[0]
    return z,path,poses


def train(m):
    held = set(r['launch'] for r in _read(R.PLAN)['rows'])
    lessons = []
    for f in _read(PLAN)['paths']:
        for pt in _read(Path(f))['points']:
            assert pt['card']['id'] not in held
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if not c['legal'] or not k or len(w['ticks'])<=8:
                    continue
                h = w['ticks']
                x = h[8]['x']
                if h[0]['x'][4]>-4.25 or x is None or x[4]>-3.45:
                    continue
                e = c['eligibility'] or {}
                if e.get('slow') or e.get('early'):
                    continue
                m.policy.active = bool((e.get('right') or {}).get('use'))
                if (e.get('route') or {}).get('use'):
                    d = m.wing.read(8,x)
                else:
                    d = m.policy.read(8,x)[0][8:]
                q,prev,ref = map(np.asarray,(h[8]['q'],h[7]['q'],h[8]['ref']))
                pred = anticipate(m,x,q,prev,ref,d)
                if pred is None:
                    continue
                np.testing.assert_allclose(m.actor.act('optical',d[0],q,prev,ref,m.limits),
                                           pt['actions'][w['t']+8],rtol=0.,atol=1e-10)
                z = pred[0]
                out = next(v for v in pt['events'] if w['t']<v['step']<=c['t']+1 and
                           v['kind']=='separation' and v.get('collider')=='learner_racket')
                lessons.append(dict(launch=pt['card']['id'],k=k,tilt=float(z[7]),pred=float(z[19]),
                                    observed=out['velocity'][1]))
    powered = [r for r in lessons if r['observed']>=2.8]
    assert len(lessons)>=30 and len(powered)>=20
    readout = dict(tilt=float(np.median([r['tilt'] for r in powered])),
                   speed=float(np.quantile([r['pred'] for r in powered],.25)))
    _write(POLICY,readout)
    s = dict(protocol=_hash(PLAN),readout=_hash(POLICY),n=len(lessons),powered=len(powered),
             launches=len(set(r['launch'] for r in lessons)),lessons=lessons)
    _write(ROOT/'summary.json',s)
    print('teacher',len(lessons),len(powered),readout,flush=True)


def response(m,pred,readout):
    if pred is None:
        return None,None
    z,path,poses = pred
    excess = z[7]-readout['tilt']
    note = dict(tilt=float(z[7]),speed=float(z[19]),time=float(z[0]*60.))
    if excess<=.03 or z[19]>=readout['speed'] or z[0]*60.<2.:
        return None,note
    t = z[0]*60.
    j = min(10,max(1,int(np.ceil(t))))
    blend = t-j+1
    def local(i):
        e = .001*np.eye(5)
        y = m.mapper.predict(np.vstack([path[i]+e,path[i]-e]))
        slope = (y[:5]-y[5:]).T/.002
        slope[3:] *= np.sign(poses[i,4])
        return slope@m.impulse[i]
    left,right = local(j-1),local(j)
    center = ((1.-blend)*left+blend*right)
    speed = (right-left)*60.
    # Minimize drift in paddle position and motion while lowering the normal.
    pose = center[[0,1,2,3,5]]/np.array([.026,.040,.024,.12,.065])[:,None]
    op = np.vstack([pose,speed[:3]/1.1])
    rhs = np.zeros(len(op))
    rhs[4] = -min(.22,excess)/.065
    u = op.T@np.linalg.solve(op@op.T+.29**2*np.eye(len(op)),rhs)
    u /= max(1.,np.max(abs(u))/.65)
    return u.reshape(10,5),note


class Select(R.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        u = super().step(j,x,q,prev,ref,limits)
        if j==8:
            self.change,self.note = response(self.m,anticipate(self.m,x,q,prev,ref,raw(self,j)),
                                             self.m.pitch)
        if 8<=j<18 and self.change is not None and self.m.dose:
            d = raw(self,j)
            if d is not None and len(d):
                return self.m.actor.act('optical',d[0]+self.m.dose*self.change[j-8],q,prev,ref,limits)
        return u


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    train(R.T.motor('prior'))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
