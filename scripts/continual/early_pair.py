"""CL644. For one new camera arrangement erase the first pair before estimation."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
from . import survey_steering as prior,drop_feedback as rig,late_range,scatter
from .survey_steering import worker,digest,fit,trial,start,ROLES,transform,learned

ROOT = Path('artifacts/cl644_early_pair')
SCREEN = ROOT/'screen.json'
RIGS = rig.RIGS


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    roll,side = divmod(i,2)
    release = ((0.,-.003,.267),((2*side-1)*.043,.012,-.01))
    cfg = dict(damping=.89,paddle_mass=1.19,mass=1.01,gain=.962,delay_steps=4,drag=.957,friction=1.09)
    return 'high',(2*roll-1)*1.08,(release,(cfg,2))


def screen():
    begin = process_time()
    profile = Path(os.environ['WRIST_PROFILE'])
    src = prior.ROOT/'intact-0.json.gz'
    assert digest(profile)==worker._read(src)['profile_sha256']
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,prior.survey.SCREEN,Path(rig.__file__),
             Path(fit.__file__),Path(fit.detect.__file__),Path(fit.detect.fast_white.__file__).with_suffix('.cpp')}
    delta = worker._read(prior.survey.SCREEN)['delta']
    rows = []
    for i in (0,2):
        with patch.multiple(fit.prior,RIGS=RIGS,condition=lambda k:condition(i)):
            rows.append(fit.inspect(0,delta,profile,((0.,0.),*fit.OFFSETS)))
    passed = all(not r['blank'] and None not in r['held'] for r in rows)
    print(rows,passed)
    worker._write(SCREEN,dict(rows=rows,passed=passed,delta=delta,cpu=process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def run(i):
    screen = worker._read(SCREEN)
    assert all(digest(k)==v for k,v in screen['pins'].items())
    if not screen['passed']:
        raise RuntimeError('Static camera check failed')
    rigs = tuple(fit.adjusted(r,screen['delta']) for r in RIGS)
    files = (Path(__file__),ROOT/'PROTOCOL.md',SCREEN,learned.source.split.DATA,
             *(Path(m.__file__) for m in (prior,fit,trial,learned,prior.prior,learned.prior,late_range,rig)))
    launch = scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with patch.object(start,'Range',trial.camera),patch.object(scatter,'run',left):
        start.run(ROOT/'normal',i,rigs,condition,ROLES,transform,files)
        with patch.object(start.wrist.vision,'estimate',late_range.delay):
            start.run(ROOT/'missing',i,rigs,condition,ROLES,transform,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    i = int(sys.argv[1])
    screen() if i<0 else run(i)
