"""Which part of wrist-only experience should survive a change of dynamics?"""
from contextlib import contextmanager
from dataclasses import asdict,replace
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2184_first_apex as H
from .tt4_transfer_trial import _hash,_read,_write

X,E = H.X,H.E
M,A = X.M,X.A
ROOT = Path('artifacts/tt2200_carry_components')
PLAN = ROOT/'protocol.json'
ROLES = ['carry','reset','response','gravity','assumed']
PROFILES = dict(
    AE=replace(X.PROFILES['AB'],mass=1.08,gravity=1.08,gain=1.03,friction=1.19,bearing_deg=151.,mean_mps=.56),
    AF=replace(X.PROFILES['AA'],mass=.92,gravity=.92,gain=.88,damping=1.17,bearing_deg=336.,mean_mps=.66),
    AG=replace(X.PROFILES['AD'],mass=1.16,gravity=1.13,gain=.96,stiffness=1.12,bearing_deg=62.,mean_mps=.61),
    AH=replace(X.PROFILES['AC'],mass=.83,gravity=.87,gain=1.11,drag=.87,bearing_deg=248.,mean_mps=.59))
JOBS = list(zip(range(2200121201,2200121205),PROFILES,strict=True))


def design():
    ROOT.mkdir()
    p = _read(X.PLAN)
    files = [Path(m.__file__) for m in (X,H,E,A,H.B)]+[Path(__file__),H.ROOT/'summary.json',X.PLAN]
    p['pins'].update({str(f):_hash(f) for f in files})
    _write(PLAN,dict(p,roles=ROLES,physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,
        method='Four unseen wrist-only combinations on the simulated assembly. '
        'Carry TT2182 across drops with hybrid table revisit between drops. '
        'Reset starts each release from table estimates. Response and gravity '
        'restart from table except for that one scalar carried from the previous '
        'release. Assumed starts at 0.8 instead of the wrist table estimate. '
        'All five adapt response, tilt and gravity within each drop. No bounce '
        'history on first release. Recover actual first rise by native replay '
        'including unqualified rises. Count uninterrupted verified flights, '
        'report terminations, separate 270-command censored runs.',
        gate='Retain exact table revisits and reach ten on >=3/4 in carry. '
        'Credit each carry component vs reset or table response vs assumed '
        'only with more runs at ten, no fewer at cap, and lower absolute '
        'first rise error averaged over all four. No retuning.'))


def factory(roles):
    # TT2060 constructs one actor for the carry sequence and one per drop
    # elsewhere. Keep a reference only to copy a selected scalar at creation.
    order = iter((r,j) for r in roles for j in range(1 if r=='carry' else len(JOBS)))
    prev = None
    def player(nominal,limits,lens,role):
        nonlocal prev
        name,i = next(order)
        assert role=='motor'
        actor = X.player(nominal,limits,lens,role)
        b = actor.bounce
        if name=='assumed':
            b.e = .8
        elif i and name=='response':
            b.e = prev.e
        elif i and name=='gravity':
            b.g = prev.g
        prev = b
        return actor
    return player


@contextmanager
def study(roles):
    with (patch.multiple(E,ROOT=ROOT,PLAN=PLAN,PROFILES=PROFILES,JOBS=JOBS,ROLES=roles),
          patch.object(M,'player',factory(roles))):
        yield


def run(role,slot):
    assert role in ROLES
    with study([role]):
        E.run(role,int(slot))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
