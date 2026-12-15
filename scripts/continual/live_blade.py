"""CL098. Single-frame estimate of the blade's height under the ordinary motor."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import blade_deck as deck,live_impulse as live,blade_prediction as motor
from .blade_deck import ROOT,PLAN,_read,_write,digest
from .blade_router import features,b,entry,m

PRIOR = ROOT/'practice.npz'
ROLES = ('ordinary','online','frozen')
BASE = live.base.motion
BUILD = live.protocol
Y = -1.53
LIMITS = live.base.deck.live_wing.w.m.cap.DATA


def fit():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {PLAN,Path(__file__),LIMITS,b.DATA,body.MODEL,entry.DATA}
    files.update(Path(x.__file__) for x in (body,m,motor.router))
    arm = body.Arm()
    memory = m.Residual(24)
    with np.load(entry.DATA) as reg,np.load(LIMITS) as lim,np.load(b.DATA) as f:
        for n,(a,_,i,j,k) in enumerate(f['index']):
            folder = b.PANELS[a][1]
            src = folder/f'fixed-{i:02}.json.gz'
            assert digest(src)==_read(folder/'fixed.json')['files'][i]
            files.update([src,folder/'fixed.json'])
            seq = _read(src)['points'][j]['windows'][k]['ticks']
            forecast = f['forecast'][n,:3]*[1,1,4]
            x = features(seq[0],f['u'][n],forecast,lim['limits'])
            z = next(z for end in range(2,len(seq)+1)
                     if (z:=crossing(arm,reg['shift'][2],seq[end-2:end])) is not None)
            memory.observe(x,np.array([z-1.,0.,0.]))
    assert memory.count==41
    np.savez_compressed(PRIOR,cov=memory.cov,weights=memory.weights,count=memory.count)
    files.add(PRIOR)
    _write(PRIOR.with_suffix('.json'),{str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


def crossing(arm,shift,pair):
    if len(pair)!=2:
        return None
    a,b = [t['x'] for t in pair]
    if a is None or b is None or not (a[1]>Y>=b[1] and b[4]<-.85):
        return None
    f = (Y-a[1])/(b[1]-a[1])
    z = arm.pose([t['q'] for t in pair])[:,2]
    return float(z[0]+f*(z[1]-z[0])+shift)


class Route:
    def __init__(self,role):
        from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
        self.role = role
        self.arm = body.Arm()
        self.forecast = opt.flight
        self.center = float(np.pi/2-np.arctan2(*self.arm.coef[-2:,1][::-1]))
        stand = body.Arm()
        stand.coef[:3,0] += b.stand.DELTA
        with np.load(motor.policy.DATA) as f,np.load(entry.DATA) as reg,np.load(PRIOR) as data:
            self.drives = motor.policy.encode(stand,f['keys'],f['strokes'])
            self.shift = reg['shift'][2]
            self.memory = m.Residual(24)
            self.memory.weights,self.memory.cov,self.memory.count = data['weights'],data['cov'],int(data['count'])
            self.frozen = data['weights']
        self.game = []
        self.check = None
        self.pending = None
        self.earned = False

    def start(self):
        self.game.append([])
        self.pending = None

    def motion(self,F,tick,limits,bank,amount):
        u = BASE(F,tick,limits,bank,amount)
        f = self.forecast(tick['x'])
        if self.check is not None:
            active = next(self.check)['high']
        else:
            x = features(tick,u,f[:3]*[1,1,4],np.asarray(limits))
            gap = float(f[1]-1.-self.memory.predict(x)[0])
            fixed = float(f[1]-1.-(x@self.frozen)[0])
            high = self.earned and gap>.076
            active = bool(high and self.role!='ordinary')
            record = dict(earned=self.earned,high=active,gap=gap,frozen_gap=fixed,
                          frozen_high=bool(self.earned and fixed>.076),n=self.memory.count,observed=None)
            self.game[-1].append(record)
            self.pending = (record,x) if self.earned and not active else None
        if active:
            v = motor.high(self.drives,f,self.center,np.asarray(limits),amount)
            u = motor.policy.motion(tick['ref'],np.asarray(limits),v[None])[0]
        assert u.shape==(32,5) and abs(u).max()<=.800000001
        return u

    def observe(self,pair):
        if self.pending is None or self.check is not None:
            return
        z = crossing(self.arm,self.shift,pair)
        if z is not None:
            record,x = self.pending
            record['observed'] = z
            if self.role=='online':
                self.memory.observe(x,np.array([z-1.,0.,0.]))
            self.pending = None


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def context():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,ROLES=ROLES)


def protocol(slot,role):
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    with context():
        p = BUILD(slot,role)
    files = {Path(__file__),PRIOR,PRIOR.with_suffix('.json'),motor.policy.DATA,body.MODEL}
    files.update(Path(module.__file__) for module in (motor,motor.router,motor.policy,motor.w,motor.w.transfer.t,
                                                      m,body,opt))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(gate='CL098 paired complete pilot on fresh starts.')
    return p


def run(slot,role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    L = task.F.L.G.L
    assert all(digest(k)==v for k,v in _read(PRIOR.with_suffix('.json')).items())
    agent = Route(role)

    class Grip(live.Calibration):
        def start(self):
            super().start()
            agent.start()

    class Player(L.Player):
        def command(self,*args,**kwargs):
            agent.earned = bool(self.updates)
            u = super().command(*args,**kwargs)
            if self.windows and agent.pending is not None:
                w = self.windows[-1]
                if w['t']+len(w['ticks'])==self.tick:
                    agent.observe(w['ticks'][-2:])
            return u

    verify_prior = L.verify
    def verify(g,*args,**kwargs):
        agent.check = iter(agent.game[g['index']])
        try:
            answer = verify_prior(g,*args,**kwargs)
            assert next(agent.check,None) is None
            return answer
        finally:
            agent.check = None

    with (context(),patch.multiple(live,protocol=protocol,Calibration=Grip),
          patch.object(live.base,'motion',agent.motion),patch.multiple(L,Player=Player,verify=verify)):
        live.run(slot,role)
    assert len(agent.game)==4
    _write(folder(slot,role)/'choices.json',agent.game)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        fit()
    else:
        run(int(sys.argv[1]),sys.argv[2])
