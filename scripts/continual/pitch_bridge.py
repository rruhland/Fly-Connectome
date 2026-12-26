"""CL1489. Transfer the inferred attachment tilt into a practiced bounce learner."""
from pathlib import Path
import json
from resource import getrusage,RUSAGE_CHILDREN
import sys
from time import process_time
from unittest.mock import patch
from . import ready_normal as table, renew_motion as base, wrist_prior as wrist

ROOT = Path('artifacts/cl1489_pitch_bridge')
SOURCE = table.ROOT/'results.json'
MODES = ('vision','table','sign','single')


def cpu():
    children = getrusage(RUSAGE_CHILDREN)
    return process_time()+children.ru_stime+children.ru_utime


def estimates(group):
    # Explicit allowlist: no target, body state or grading data.
    return dict(table=group['final'],sign=group['fixed'],single=group['first'])


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


def drop(g,mode,estimate):
    output = path(g,mode)
    assert not output.exists()
    calls = []
    previous = wrist.estimate
    def anchor(model,x):
        raw = previous(model,x)
        calls.append(raw)
        return raw if mode=='vision' else estimate
    # The physical fixture and visual appearance use the same changed tilt.
    angles = tuple((a,a) for a in table.ANGLES)
    with (patch.object(base.original,'ANGLES',angles),patch.object(wrist,'estimate',anchor),
          base.condition('cl1434','vision') as run,run.setup(g)):
        offers = list(run.play.offers(g))[:2]
        with (patch.object(run.play,'offers',lambda k:offers),
              patch.object(run.play,'path',lambda k:output)):
            run.play.generate(g)
    assert len(calls)==1 and output.exists()
    return calls[0]


def run(g):
    src = json.loads(SOURCE.read_text())
    assert src['passed']
    values = estimates(src['groups'][g])
    raw = {}
    for mode in MODES:
        raw[mode] = drop(g,mode,values.get(mode))
        print(g,mode,raw[mode],cpu(),flush=True)
    assert len(set(raw.values()))==1
    with (ROOT/f'cost-{g}.json').open('x') as f:
        pins = {str(p):table.frame.digest(p) for p in
                (Path(__file__),ROOT/'PROTOCOL.md',SOURCE,*[path(g,m) for m in MODES])}
        json.dump(dict(cpu=cpu(),raw=raw,pins=pins),f)
        f.write('\n')


if __name__=='__main__':
    run(int(sys.argv[1]))
