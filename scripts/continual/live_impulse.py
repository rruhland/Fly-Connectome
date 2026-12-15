"""CL087. Update a direct stroke as soon as its predecessor produces a visible departure."""
from itertools import chain
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import impulse_deck as deck,table_impulse as sensor,self_view
from .impulse_deck import ROOT,PLAN,_read,_write,digest

base = sensor.play
ROLES = ('carry','zero','reset')
ANGLES = (.10,-.10,.14,-.14)
CAMERA = self_view.c.ROOT/'protocol.json'


class Calibration:
    def __init__(self,arm,shift,role):
        self.arm,self.shift,self.role = arm,shift,role
        self.amount = 0.

    def start(self):
        if self.role=='reset':
            self.amount = 0.

    def receive(self,ticks,start,packet):
        read = sensor.observe(self.arm,self.shift,ticks,start,[packet])
        if self.role!='zero' and not self.amount and read['estimate'] is not None:
            self.amount = float(.12*np.sign(read['estimate']))
        return read


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def protocol(slot,role):
    reserve = _read(deck.DECK)
    assert all(digest(k)==h for k,h in reserve['pins'].items())
    deck.validate(reserve['deck'])
    p = _read(base.SOURCE)
    files = [PLAN,base.SOURCE,deck.DECK,sensor.entry.DATA,CAMERA,Path(__file__)]
    files += [Path(o.__file__) for o in (deck,deck.old,base,base.stand,sensor,sensor.entry,
              sensor.impulse,sensor.entry.pass_check,self_view,self_view.c,base.old.base)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(mode='direct',fixture_role=role,reach_verified_for_stand=False,case=slot,
             deck=deck.old.split(reserve['deck'],slot),seed=deck.SEED,allocator_files=reserve['allocator_files'],
             source=str(deck.DECK),method=str(PLAN),gate='CL087 online pilot only.')
    return p


def passive(a):
    import mujoco
    cam = a.model.camera('tt19_wrist')
    original = float(cam.fovy[0])
    try:
        cam.fovy[0] = 124.
        views = self_view.c.WristViews(mujoco,a,dict(_read(CAMERA)['camera'],vertical_fov_deg=124.),None)
        frame = self_view.capture(mujoco,views,np.eye(3))
    finally:
        cam.fovy[0] = original
    assert frame.shape==(288,384,3),frame.shape
    return frame


def run(slot,role):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task,tt1065_rotary_transfer as body
    F = task.F
    L = F.L.G.L
    G = L.H.G
    root = folder(slot,role)
    root.mkdir(exist_ok=True,parents=True)
    plan = root/'protocol.json'
    assert role in ROLES and not plan.exists()
    p = protocol(slot,role)
    _write(plan,p)
    with np.load(sensor.entry.DATA) as f:
        cal = Calibration(body.Arm(),f['shift'],role)
    current = {}
    checking = None

    class Player(L.Player):
        def command(self,x,q,ref,stride,lo,hi):
            u = super().command(x,q,ref,stride,lo,hi)
            if self.windows:
                window = self.windows[-1]
                outgoing = window.get('outgoing',[])
                if len(outgoing)==1 and outgoing[0][0]==self.tick-1:
                    reading = cal.receive(window['ticks'],window['t'],outgoing[0])
                    current['updates'].append([len(current['choices'])-1,outgoing[0][0],reading])
            return u

    class Every(F.L.Select):
        def step(self,j,x,q,prev,ref,limits):
            if not j:
                if self.m.recheck is None:
                    self.m.has_return = True
                else:
                    it = self.m.prior_returns
                    next(it)
                    self.m.prior_returns = chain([True],it)
            return super().step(j,x,q,prev,ref,limits)

    def gesture(tick,limits,bank,k):
        assert k==1
        if checking is not None:
            amount = next(checking)
        else:
            amount = cal.amount
            current['choices'].append(amount)
        return base.motion(F,tick,limits,bank,amount)

    original_verify = L.verify
    def verify(g,*args,**kwargs):
        nonlocal checking
        checking = iter(g['impulse']['choices'])
        try:
            answer = original_verify(g,*args,**kwargs)
            assert next(checking,None) is None
            return answer
        finally:
            checking = None

    original = G.E.J.F.X.native
    def native(i,*args):
        cal.start()
        current.clear()
        current.update(before=cal.amount,choices=[],updates=[])
        a = G.S.M.WORLD[0][0]
        first = []
        launch = a.launch
        def begin(*pargs,**kwargs):
            status = launch(*pargs,**kwargs)
            if not first:
                first.append(passive(a))
            return status
        with patch.object(a,'launch',begin):
            game = original(i,*args)
        path = root/f'grip-{i:02}.npz'
        np.savez_compressed(path,rgb=first[0])
        game['impulse'] = dict(current,after=cal.amount,grip=digest(path))
        return game

    worker = G.S.C.worker
    cores = sorted(os.sched_getaffinity(0))
    core = cores[slot%len(cores)]
    def setup(_):
        worker([core])
        os.sched_setaffinity(0,{core})
        a = G.S.M.WORLD[0][0]
        geometry = base.stand.describe(a)
        assert geometry['support']==['cl026_support']
        settings = base.old.base.check(a.model,ANGLES[slot]/.06)
        _write(root/'geometry.json',dict(geometry=geometry,settings=settings))

    with (task.J.study(root.parent),patch.object(G.S.C,'worker',setup),
          patch.object(L,'N',deck.old.N),patch.object(F.L,'Select',Every),
          patch.multiple(L,Player=Player,verify=verify),patch.object(G.E.J.F.X,'native',native),
          patch.object(F,'gesture',gesture),patch.object(base.old.observer.job,'ANGLES',ANGLES),
          base.old.observer.job.scene(slot),base.stand.arena_context()):
        F.play('direct',core)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
