"""Wrist target, surveyed encoder chain and table-game motor data without optical labels."""
from dataclasses import asdict,replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1960_wrist_registration as F, tt653_body_feedback as E
from .tt4_transfer_trial import _hash,_read,_write

B,P,A = F.baseline,F.P,F.A
ROOT = Path('artifacts/tt1970_wrist_chain')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'motor.npz'
PROFILES = dict(
    J=replace(B.PROFILES['G'],mass=.934,stiffness=1.118,damping=.937,gain=1.014,
              bearing_deg=33.,mean_mps=.51,gust_mps=.32,gust_hz=1.09),
    K=replace(B.PROFILES['H'],mass=1.087,stiffness=.939,damping=1.072,gain=.959,
              bearing_deg=247.,mean_mps=.41,gust_mps=.31,gust_hz=.95),
    L=replace(B.PROFILES['I'],mass=1.028,stiffness=.949,damping=.978,gain=.929,
              bearing_deg=120.,mean_mps=.58,gust_mps=.26,gust_hz=.73))
JOBS = list(zip(range(1970121201,1970121204),PROFILES,strict=True))
ROLES = ['motor','zero','external']


def learn():
    # No ball-visibility filter. Use only paired encoder traces, references,
    # and the earlier split, without any previous paddle or rebound labels.
    plan = _read(E.PLAN)
    ids = _read(E.INDEX)['rows']
    groups,files = [],[]
    for i in plan['use']:
        if ids[i]['parent'] in plan['held']:
            continue
        states = []
        for j in range(13):
            path = E.source(i,j)
            assert _hash(path)==plan['pins'][str(path)]
            files.append(path)
            row = _read(path)
            prev = row['cut']['prev']
            trace = []
            for t in row['public_suffix'][:22]:
                trace.append(E.body(t['q'],prev,t['ref']))
                prev = t['q']
            states.append(np.array(trace))
        for seq in states[1:]:
            n = min(len(seq),len(states[0]))
            if n>=6:
                diff = seq[:n]-states[0][:n]
                groups.append((diff,np.diff(diff[:,:5]+diff[:,10:],axis=0)))
    return E.learn(groups),len(groups),files


def design():
    ROOT.mkdir()
    motor,n,files = learn()
    np.savez_compressed(MODEL,w=motor)
    files.extend(Path(m.__file__) for m in (F,E,B,B.N.M,B.N.M.T,B.L,A,P.D,F.audit))
    files.extend([Path(__file__),MODEL,E.PLAN,E.INDEX,F.ROOT/'wrist.npz',F.ROOT/'survey.json',
                  B.PLAN,B.N.M.T.A.MODEL])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        groups=n,physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,roles=ROLES,
        method='Three new simulated physics combinations. Wrist-only registration '
        'from TT1960 removable target. Replace TT1065 optical body by rigid encoder '
        'chain from the installation survey with the instructed level home pose. '
        'Compare using vs omitting delay from TT573 table encoder data only. '
        'Set restitution to .8, a favorable assumption from TT1902. Compare '
        'against externally informed TT1960 body and table rebound on identical '
        'releases. Every role has the same designed bounce skill and TT1840 '
        'within-drop correction. No earlier bounce records. 270 control cap.',
        gate='Seek ten verified flights on two of three and at least as many '
        'ten-flight runs as external. Credit encoder transfer only if more '
        'ten-flight runs than zero-delay or lower first-rise MAE with equal '
        'survival. Report every first rise, failure, and clearance.'))


class Chain:
    def __init__(self,cam,motion):
        self.cam,self.motion = cam,motion
        self.home = None

    def pose(self,q):
        if self.home is None:
            self.home = self.cam.at(q)
        current = self.cam.at(q)
        rot = current.rotation.T@self.home.rotation
        center = current.eye + rot@(np.asarray(P.S.W.CENTER)-self.home.eye)
        return np.r_[center,rot[:,2]][None]

    def tangent(self,q):
        self.pose(q)
        u = np.eye(5)*1.e-4
        return np.stack([(self.pose(q+d)[0]-self.pose(q-d)[0])/.0002 for d in u],axis=1)


def player(nominal,limits,lens,role):
    if role=='external':
        return B.Actor(nominal,limits,lens,_read(B.PLAN)['transfer'])
    assert role in ('motor','zero')
    with np.load(MODEL) as f:
        w = f['w'] if role=='motor' else None
    with patch.object(B.N.M.T.A,'Arm',lambda:Chain(nominal,w)):
        return B.Actor(nominal,limits,lens,.8)


def run(slot):
    slot = int(slot)
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    seed,key = JOBS[slot]
    nominal = F.audit.survey(_read(F.ROOT/'survey.json'))
    lens = F.calibrate()['checkpoint']
    lag = B.N.M.lag
    with (P.J.G.longer_neck(),patch.object(P.B.board,'drawing',P.H.B.drawing),
          P.B.board.builder(P.B.SPEC),patch.object(P.D,'PROFILES',PROFILES),
          patch.object(B.N.M,'lag',lambda w,a,r:0. if w is None else lag(w,a,r))):
        guard = P.J.audit.drops.audit_cad()
        w = P.D.make_world(key,view='wrist')
        try:
            w.arena.model.camera(P.B.WRIST_CAMERA).fovy[0] = P.B.FOV
            for role in ROLES:
                m = player(nominal,w.limits,lens,role)
                assert m.bounce.trials==0
                trial,rgb = A.drop(w,m,seed,270)
                proof = P.D.check_drop(trial,guard)
                tape = dict(protocol=_hash(PLAN),role=role,trial=trial,rgb=rgb,proof=proof,
                            history=m.history,state=m.bounce.state(),survey=B.survey(nominal),
                            limits=[u.tolist() for u in w.limits],delay=m.bounce.delay)
                _write(ROOT/f'{key}-{role}.json.gz',tape)
                print(key,role,trial['score'],trial['reason'],m.bounce.delay,flush=True)
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
