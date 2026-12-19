"""CL635. Verify clean backgrounds independently on each wrist pitch pair."""
from pathlib import Path
from dataclasses import replace
from time import process_time
from unittest.mock import patch
import os
import sys
from . import wrist_pitch as fit
from .wrist_pitch import worker,digest,trial,prior,start

ROOT = Path('artifacts/cl635_static_selection')
SCREEN = ROOT/'screen.json'
ROLES = ('half',)
RIGS = (prior.RIGS[0],replace(prior.RIGS[1],outside=(.425,-.37,.575),vertical_fov=52.))


def allowed(rows):
    return (len(rows)==4 and all(not any(r['empty']) for r in rows)
            and all(None not in r['held'] for r in rows if r['delta']))


def survey():
    begin = process_time()
    profile = Path(os.environ['WRIST_PROFILE'])
    src = prior.ROOT/'half-0.json.gz'
    assert digest(profile)==worker._read(src)['profile_sha256']
    files = {Path(__file__),ROOT/'PROTOCOL.md',fit.FIT,Path(fit.__file__),src,Path(prior.__file__)}
    recorded = worker._read(fit.FIT)
    assert all(digest(k)==v for k,v in recorded['pins'].items())
    change = recorded['delta']
    reports = []
    condition = prior.condition
    sight = fit.detect.sight
    def detect(frame):
        item = sight(frame)
        signals.append(item is not None)
        return item
    for index in range(2):
        rows = []
        for delta in (0,change):
            for side in (0,1):
                signals = []
                with patch.multiple(prior,RIGS=RIGS,condition=lambda k:condition(k+side)),patch.object(
                        fit.detect,'sight',detect):
                    r = fit.inspect(index,delta,profile,((0.,0.),*fit.OFFSETS))
                assert len(signals)==32 and r['blank']==any(signals[:2])
                rows.append(dict(delta=delta,side=side,empty=signals[:2],held=r['held']))
                print(index,delta,side,signals[:2],r['held'].count(None),flush=True)
        reports.append(dict(rows=rows,allowed=allowed(rows)))
    worker._write(SCREEN,dict(reports=reports,delta=change,cpu=process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


def run(i):
    d = worker._read(SCREEN)
    assert all(digest(k)==v for k,v in d['pins'].items())
    if not d['reports'][i//2]['allowed']:
        print('Blocked by stationary screen',i,flush=True)
        return
    files = (Path(__file__),ROOT/'PROTOCOL.md',SCREEN,Path(fit.__file__),Path(prior.__file__),Path(trial.__file__))
    for name,delta in [('original',0),('pitched',d['delta'])]:
        rigs = tuple(fit.adjusted(r,delta) for r in RIGS)
        folder = ROOT/name
        folder.mkdir(exist_ok=True)
        with patch.object(start,'Range',trial.camera):
            start.run(folder,i,rigs,prior.condition,ROLES,trial.transform,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    i = int(sys.argv[1])
    survey() if i<0 else run(i)
