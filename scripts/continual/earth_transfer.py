"""CL671. Bring the changed-gravity learner back to an Earth-gravity first drop."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import motion_innovation as prior
from .motion_innovation import warm,stream,center,panel,wrist,worker,digest,frame

ROOT = Path('artifacts/cl671_first_response')
ROLES = ('aligned','online','static','frozen','cold','empty','assisted')


def omitted(i):
    return i in (0,3)


def condition(i):
    tag,angle,(_,(_,lag)) = panel.condition(i)
    sign = 1 if i%2 else -1
    k = int(omitted(i))
    j = i//2
    release = ((-.005*sign,(.004,-.004)[k],(.257,.282)[k]),(sign*.046,(-.016,.021)[j],(.014,-.01)[k]))
    cfg = dict(paddle_mass=(1.22,1.145)[j],mass=(.967,1.025)[i%2],drag=(.904,1.12)[k],
               gain=(.916,.951)[j],friction=(1.15,.87)[i%2],damping=(1.24,.839)[k],delay_steps=(3,4)[k])
    return tag,angle,(release,(cfg,lag))


def build(bank,view,role,make,*args):
    if role=='assisted':
        step = prior.prior.trial.transform(view,role,make,*args)
        p = step.__self__.player.controller
        p.flight = stream.Clock(p.flight.flight,'keep')
        return step
    if role in ('frozen','empty'):
        body,optics = ('frozen','static') if role=='frozen' else ('cold','cold')
        step = prior.prior.BASE(bank,view,body,make,*args)
        step.__self__.player.flight = stream.Clock(prior.Motion(prior.weights(),optics),'keep')
        return step
    return prior.build(bank,view,role,make,*args)


def run(i):
    files = {ROOT/'PROTOCOL.md',panel.SCREEN,prior.DATA,Path(__file__)}
    files.update(Path(m.__file__) for m in (panel,prior,stream,frame,center,prior.prior,prior.prior.trial,
        prior.prior.trial.panel.job.source,prior.prior.trial.panel.job.source.assisted))
    warm.drop.prior_map(files)
    bank = warm.warm(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(center.fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = center.scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with (patch.object(center.start,'Range',prior.prior.trial.camera),patch.object(wrist,'Cameras',stream.Cameras),
          patch.object(center.scatter,'run',left),patch.object(stream.Cameras,'omit',omitted(i))):
        center.start.run(ROOT,i,rigs,condition,ROLES,lambda *a:build(bank,*a),tuple(files))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
