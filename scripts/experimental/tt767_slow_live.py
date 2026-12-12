"""Live native matched check of the sensor-indexed drive on TT756."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt766_continuous_drive as D
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,P = D.J,D.P
A,S,O,V = J.A,J.S,J.O,J.R
ROOT = Path('artifacts/tt767_slow_live')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    D.check()
    src = D.ROOT/'summary.json'
    assert _read(src)['advance']
    files = [Path(__file__),Path(D.__file__),Path(J.__file__),Path(O.__file__),D.PLAN,src,D.BANK,
             D.ROOT/'fit.json',J.PLAN,J.ROOT/'summary.json',D.F.MODEL,P.H.MODEL]
    cases = []
    for idx,(r,w,_) in enumerate(D.candidates()):
        if r['panel']!='replication':
            continue
        f = J.F.ROOT/f"frozen-{r['i']:02}.json.gz"
        files.append(f)
        pt = _read(f)['points'][r['j']]
        arrival = A.receipts.arrival(pt['events'],pt['placements']['delivered'][r['k']])
        cases.append(dict(r,idx=idx,file=str(f),arrival=arrival,leg=r['k'],cost=r['t']+350))
    assert len(cases)==19
    _write(PLAN,dict(jobs=V.assign(cases),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT756 all 19 TT766 slow trigger receipts on live camera under TT478, exact '
        'point controls before +6. From +6 issue one feedback movement from each new sight, '
        'commit at <=6.5 ticks from +10 or +20, then live TT754 feedback until ten commands '
        'or visible departure. Hold to award. Reissue every short tape and require identical '
        'events, native credit, duration and arrival. No label or future input. Historical '
        'timing selected after inspection, nominal rehearsal and teacher grades seen.',
        gate='Require >=6 net recoveries, <=1 loss and at least one opening saved. Then '
        'try complete games on historical assignments with unchanged fixed rule.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


class Slow:
    def __init__(self,m):
        self.model = m
        self.release = None
        self.drive = None
        self.expired = False

    def command(self,j,x,q,prev,ref,limits):
        if x is not None and x[4]>.85:
            self.expired = True
        if self.expired:
            return np.zeros(6)
        if self.release is None:
            if x is not None and x[4]<-.85:
                if j>=10 and (D.remaining(x)<=6.5 or j>=20):
                    self.release = j
                    self.drive = self.model.finish(x,q,prev,ref)
                else:
                    self.drive = self.model.free(x)
            if j>=20:
                self.release = j
        idx = 0 if self.release is None else j-self.release
        if idx>=10:
            return np.zeros(6)
        return self.model.actor.act('optical',self.drive[idx],q,prev,ref,limits)


def trigger(x):
    return x is not None and x[4]<-.85 and D.remaining(x)>12.2


def live(m,c):
    pt = _read(Path(c['file']))['points'][c['j']]
    w = pt['windows'][c['leg']]
    start = w['t']+6
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    movement = Slow(m)
    tape,history = [],[]
    for t in range(start+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        if t>=w['t']-14:
            history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        if t<start:
            u = np.array(pt['actions'][t])
        else:
            if t==start:
                assert history==w['pre']+w['ticks'][:7] and trigger(x)
                state = O.save(a)
            u = movement.command(t-w['t'],x,q,prev,ref,(stride,lo,hi))
            if t-start<24:
                tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or (t>=start and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    offer = O.rally_outcomes(a.events)[c['leg']]
    assert offer['reward'] is not None
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(offer['legal'],t-start+1,digest)
    return dict(case=c,history=history,tape=tape,replay=replay,release=movement.release)


def path(c):
    return ROOT/f"shot-{c['idx']:02}.json.gz"


def run(part):
    p = check()
    S.C.worker([part])
    S.M.WORLD[0][0].max_steps = 1000000
    m = D.Field()
    for c in p['jobs'][part]:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            result = live(m,c)
        _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-start,**result))
        print(c['idx'],c['paid'],result['replay']['legal'],result['release'],flush=True)


def report():
    p = check()
    model = D.Field()
    cases = sorted(sum(p['jobs'],[]),key=lambda r:r['idx'])
    rows = [_read(path(c)) for c in cases]
    old = _read(D.ROOT/'summary.json')['rows']
    for c,r in zip(cases,rows,strict=True):
        assert r['protocol']==_hash(PLAN) and r['case']==c and r['replay']['commands']==digest_json(r['tape'])
        motion = Slow(model)
        h = r['history']
        for j,u in enumerate(r['tape'],6):
            now = h[14+j]
            v = motion.command(j,now['x'],np.array(now['q']),np.array(h[13+j]['q']),np.array(now['ref']),model.limits)
            assert v.tolist()==u
        assert r['release']==motion.release
    a = np.array([c['paid'] for c in cases],bool)
    b = np.array([r['replay']['legal'] for r in rows],bool)
    o = np.array([c['first'] for c in cases],bool)
    y = np.array([old[c['idx']]['grades'][3][1] for c in cases],bool)
    s = dict(n=len(rows),before=int(sum(a)),after=int(sum(b)),lost=int(sum(a&~b)),saved=int(sum(~a&b)),
             opening=int(sum(o&~a&b)),agree=int(sum(b==y)),cpu=sum(v['cpu'] for v in rows))
    s['advance'] = s['after']>=s['before']+6 and s['lost']<=1 and s['opening']>0
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,files={path(c).name:_hash(path(c)) for c in cases}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
