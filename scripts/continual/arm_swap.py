"""CL1575. Bidirectional exchange of the actuator response learner."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import credit_horizon_score as horizon
from .credit_horizon_score import study, read, run, job, grade, old, motor, prior

ROOT = Path('artifacts/cl1575_arm_swap')
JS = Path(__file__).with_suffix('.cjs')
JOBS = ((2,1,'once','always'),(2,1,'always','once'),
        (3,5,'prior','online'),(3,5,'online','prior'))


def path(g,j,mode):
    return study.path(g,j) if mode=='once' else run.path(g,mode)


def snapshot(rows):
    profile = old.law.response.Profile()
    for row in rows:
        data = old.replay.export.convert(row)
        if data['active'] is not None:
            tape,_ = old.replay.portable.arc.report.native(data)
            profile.follow(tape)
    return profile.save()


def verifier(j, donor):
    base = old.law.Session
    class Dual(base):
        index = -1
        def begin(self):
            super().begin()
            self.index += 1
            if self.index==j:
                self.extra = base('instant')
                self.extra.profile = old.law.response.Profile(donor)
                self.extra.begin()

        def read(self,encoder):
            current = super().read(encoder)
            return self.extra.read(encoder) if self.index==j else current

        def accept(self,delta):
            super().accept(delta)
            if self.index==j:
                self.extra.accept(delta)
    return Dual


@contextmanager
def swap(g,j,mode,donor,receipts,out):
    condition = study.fork(g,j,receipts) if mode=='once' else run.setup(g,mode,receipts)
    with condition as src:
        episode = src.play.episode
        @contextmanager
        def changed(engine,room,item,*args):
            def send(header,sample):
                if item[0][-1]==j and header and not header.get('pause'):
                    header = dict(header,swapPrior=donor)
                return engine(header,sample)
            with episode(send,room,item,*args) as record:
                yield record
        with patch.multiple(src.play,episode=changed,path=lambda k:out,SCRIPT=JS.stem):
            yield src


def main(slot):
    g,j,mode,source = JOBS[slot]
    original,other = [read(path(g,j,k)) for k in (mode,source)]
    donor = snapshot(other[:j])
    body = old.law.active.state(old.law.response.Profile(donor))
    np.testing.assert_allclose(body,other[j]['local_body'],atol=1.e-9,rtol=0)
    receipts = []
    out = ROOT/f'{mode}.json.gz'
    assert not out.exists()
    with patch.object(run,'OFFERS',run.OFFERS[:j+1]):
        with swap(g,j,mode,donor,receipts,out) as src:
            src.play.generate(g)
        rows = read(out)
        assert len(rows)==len(receipts)==j+1 and rows[:j]==original[:j]
        a,b = original[j],rows[j]
        for k in ('warm','idle','prefix','cue','local_body','x','earlier'):
            assert a[k]==b[k],k
        for x,y in zip(a['trace'],b['trace'],strict=True):
            assert x['encoder']==y['encoder'] and x['obs']==y['obs']
            if x['issued']!=y['issued']:
                break
        model = json.loads(run.MODEL.read_bytes())
        with patch.object(old.law,'Session',verifier(j,donor)):
            if mode=='once':
                w = np.asarray(json.loads((motor.ROOT/'fit.json').read_bytes())['w'])[None]
                proof = horizon.verify(rows,g,j,receipts,model,w)
            else:
                proof = prior.verify(rows,g,mode,model)
                for r,clock in zip(rows,receipts,strict=True):
                    grade.timing.verify(r,clock,run.CLOCK)
    result = horizon.same(a,b)
    assert result['altered'] is not None
    files = [Path(__file__),JS,ROOT/'PROTOCOL.md',out,path(g,j,mode),path(g,j,source)]
    for root in (study.ROOT,run.ROOT):
        p = root/'results.json'
        files.append(p)
        for k,h in json.loads(p.read_bytes())['pins'].items():
            if ':' not in k:
                assert job.base.digest(k)==h
                files.append(Path(k))
    record = dict(pins=motor.src.pins(files),mode=mode,source=source,result=result,
                  receipts=receipts,proof=proof,body=body,cpu=job.base.cpu())
    print(mode,result['altered'],result['base']['hits'],result['one']['hits'],proof,record['cpu'])
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(record,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main(int(sys.argv[1]))
