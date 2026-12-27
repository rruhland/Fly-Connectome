"""CL1832. Branch only when a new measurement on the same history is possible."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch
from contextlib import contextmanager

import numpy as np

from . import flight_narrow as narrow, return_speed as learn
from .flight_narrow import audit,base,trial,old

ROOT = Path('artifacts/cl1832_return_speed')
ROLES = ('carry','reset','secant','gravity')
SOURCE = narrow.ROOT/'results.json.gz'
P = '1813'


def folder(role,i):
    return ROOT/role/str(i//24)


def origin(i):
    j = i%24
    q = narrow.folder(P,i)/f'active-{j}.json.gz'
    return q if q.exists() else base.source(i,'active')


def replay(r,weights,method,verify):
    # Independent conversion to held-radius coordinates. Ordinary availability
    # is checked directly by the unchanged gap observer after the new size cut.
    gap = audit.measured_gap.Gap()
    read = learn.Descent(weights,method)
    active = False
    it = iter(r['detections'])
    for t in r['trace']:
        now = t['obs']['now']
        for received in t['obs']['samples']:
            d = next(it)
            stamp = d['gate']['stamp']
            assert stamp<=now==d['gate']['read']
            ball = d['ball']
            visible = bool(ball and gap.lock is not None)
            reject = visible and not .65*gap.lock[2]<ball[2]<1.45*gap.lock[2]
            pos = None
            if visible and not reject:
                x,y,r0 = gap.lock[:3]
                pos = (.020*(ball[0]-x)/r0,.020*(y-ball[1])/r0)
            view = dict(ball=None if reject else ball,face=d['face'],stamp=stamp)
            result = gap.position(view,d['wrist'],now,active)
            if reject:
                gap.gaps = 0
                gap.anchor = None
            paired = audit.paired_position.paired(stamp,view['ball'],d['face'],d['wrist'],now)
            new = read.read(stamp,pos,reject,paired,active,now,result is not None)
            if new:
                result = new
                gap.anchor = gap.previous
            expected = dict(t=stamp+.5,y=result['y'],z=result['z'],vz=result['vz']) if result else None
            if verify:
                assert received==expected,(t['i'],received,expected)
        active = bool(t.get('choice'))
    assert not list(it)
    return read.events


@contextmanager
def config(role,i):
    with (narrow.config(P,i),patch.object(trial,'ROOT',folder(role,i)),
          patch.object(old,'ROOT',folder(role,i))):
        yield


def intervention(weights,role):
    read = learn.Descent(weights,role)
    def position(self,view,wrist,now,active):
        t,b,f = view['stamp'],view['ball'],view['face']
        known = self.lock is not None
        reject = bool(b and not audit.usable(b,self.lock))
        v = narrow.position(self,view,wrist,now,active)
        pos = self.previous[1:] if known and self.previous else None
        paired = audit.paired_position.paired(t,b,f,wrist,now)
        new = read.read(t,pos,reject,paired,active,now,v is not None)
        if new:
            self.anchor = self.previous
            return dict(new,released=self.released)
        return v
    return position


def path(role,i):
    return folder(role,i)/f'active-{i%24}.json.gz'


def inputs():
    return [ROOT/'PROTOCOL.md',Path(__file__),Path(learn.__file__),SOURCE,*narrow.inputs()]


def episodes(role,group):
    weights = learn.Estimator()
    files = inputs()
    for i in range(group*6,group*6+6):
        if role!='carry':
            weights = learn.Estimator()
        before, = base.pair.read(origin(i))
        files.append(origin(i))
        opportunity = replay(before,learn.Estimator(),'secant',False)
        if opportunity:
            file = path(role,i)
            with config(role,i),patch.object(audit.measured_gap.Gap,'position',intervention(weights,role)):
                file.parent.mkdir(exist_ok=True,parents=True)
                if not file.exists():
                    trial.generate(i%24,'active',old.src.pins(files))
                else:
                    replay(base.pair.read(file)[0],weights,role,True)
            files.append(file)
        else:
            replay(before,weights,role,True)


if __name__=='__main__':
    # Four roles, eight independent histories per role.
    for j in range(*map(int,sys.argv[1:])):
        episodes(ROLES[j%4],j//4)
