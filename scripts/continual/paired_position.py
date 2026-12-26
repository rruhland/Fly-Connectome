"""CL1640. Two newly delivered ball centers can precede recovered speed."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import camera_brake as cap
from .camera_brake import job,active,fit,PANELS

ROOT = Path('artifacts/cl1640_paired_position')
JS = Path(__file__).with_suffix('.cjs')


def paired(t,ball,face,wrist,now):
    return bool(ball and face and wrist and wrist['ball'] and 0<=now-t<=.068
                and 0<=now-wrist['stamp']<=.068 and abs(t-wrist['stamp'])<=.052)


@contextmanager
def couple(play):
    stream = play.job.pair.stream

    @contextmanager
    def add(engine):
        marks = []
        with stream(engine) as act:
            motion = play.sim.motor.motion

            class Mark(motion.Identity):
                def observe(self,row,wrist,now):
                    marks.append(paired(row['stamp'],row['ball'],row['face'],wrist,now))
                    return super().observe(row,wrist,now)

            def issue(header,packet):
                assert len(marks)==len(packet['samples'])
                packet['pairNow'] = bool(marks and marks[-1])
                marks.clear()
                return act(header,packet)
            with patch.object(motion,'Identity',Mark):
                yield issue

    with patch.multiple(play.job.pair,stream=add),patch.object(play,'SCRIPT',JS.stem):
        yield


def path(g,panel):
    return ROOT/f'{panel}-{g}.json.gz'


@contextmanager
def condition(g,panel,receipts):
    with active.config(panel) as clock,job.condition(g,clock,'instant',receipts) as src:
        with couple(src.play),patch.object(src.play,'path',lambda k:path(k,panel)):
            yield src


def generate(g,panel):
    target = path(g,panel)
    assert not target.exists() and panel in PANELS and g==1
    files = [ROOT/'PROTOCOL.md',Path(__file__),JS,job.JS,active.path(g,panel,'base'),
             cap.JS,cap.path(g,panel),job.law.response.PRIOR,
             *(Path(m.__file__) for m in (job,job.host,job.camera,job.base,active.varied,active,cap,active.desk))]
    receipts = []
    with condition(g,panel,receipts) as src:
        src.play.generate(g)
        assert len(receipts)==len(job.OFFERS)
    with (ROOT/f'cost-{panel}-{g}.json').open('x') as out:
        json.dump(dict(cpu=job.base.cpu(),pins=fit.src.pins(files+[target]),receipts=receipts),out,allow_nan=False)
        out.write('\n')
    print(g,panel,job.base.cpu(),flush=True)


if __name__=='__main__':
    generate(1,sys.argv[1])
