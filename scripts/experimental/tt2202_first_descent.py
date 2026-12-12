"""Can a local wrist estimate of gravity change the very first bounce?"""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2200_carry_components as C
from .tt4_transfer_trial import _hash,_read,_write

X,E,H = C.X,C.E,C.H
ROOT = Path('artifacts/tt2202_first_descent')
PLAN = ROOT/'protocol.json'
PROFILES = {**X.PROFILES,**C.PROFILES}
JOBS = X.JOBS+C.JOBS


def baseline(key):
    return (C if key in C.PROFILES else X).ROOT/f'{key}-reset.json.gz'


def design():
    ROOT.mkdir()
    p = _read(C.PLAN)
    files = [Path(__file__),Path(C.__file__),Path(H.__file__),C.PLAN,X.PLAN]
    files += [baseline(k) for _,k in JOBS]
    p['pins'].update({str(f):_hash(f) for f in files})
    _write(PLAN,dict(p,roles=['early'],physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,
        method='Historical AA to AH resets informed the observation count. '
        'Fit acceleration once from the first four consecutive descending '
        'public wrist positions. Use 75 percent new and 25 percent nominal, '
        'retaining TT2182 within-drop updates. Reissue commands, compare first '
        'rise by physical replay, ten flights and terminal counts with reset. '
        'Unawarded first rises break the count. No new evidence for transfer.',
        gate='Require lower mean first-rise error and an additional ten-flight '
        'run overall with no reduction on either block and no fewer at cap.'))


def player(nominal,limits,lens,role):
    actor = X.player(nominal,limits,lens,role)
    b = actor.bounce
    advance = b.step
    track = []
    b.early = None
    def step(x,q,ref):
        if b.early is None and not b.hits:
            if x is None or x[5]>=0:
                track.clear()
            else:
                track.append(float(x[2]))
                if len(track)==4:
                    g = -2*np.polyfit(np.arange(4)/60.,track,2)[0]
                    if 5<g<15:
                        b.g = float(.75*g+.25*b.g)
                    b.early = [b.t+1,float(g),b.g]
        return advance(x,q,ref)
    b.step = step
    return actor


def run(slot):
    slot = int(slot)
    with (patch.multiple(E,ROOT=ROOT,PLAN=PLAN,PROFILES=PROFILES,JOBS=JOBS[slot::4],ROLES=['early']),
          patch.object(C.M,'player',player)):
        E.run('early',slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
