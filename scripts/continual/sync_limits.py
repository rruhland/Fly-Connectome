"""CL427. Compare against attainable references whenever the inferred clock changes."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import visual_sync_games as play, visual_sync_score as audit
from .visual_sync_games import game,replay,skill,prior,digest,_read,_write

ROOT = Path('artifacts/cl427_sync_limits')


class Movement(skill.Movement):
    def step(self,ref,age):
        i = self.index
        if i>=len(self.u):
            return np.zeros(5)
        if i==0:
            self.start = np.asarray(ref[:5]).copy()
            self.reference = self.start.copy()
            self.age = age
            self.gap = np.zeros(5)
        if age not in self.curves:
            self.curves[age] = skill.timing.repay(self.u,self.clock,age)
        v = self.curves[age]
        if age!=self.age:
            expected = skill.interface.quantize(self.start,self.limits,v[:i])
            self.gap = expected.sum(0)-self.issued
            self.age = age
        assert np.max(abs(ref[:5]-self.reference))<1.e-10
        cmd,self.reference = skill.interface.issue(v[i]+.25*self.gap,self.reference,self.limits)
        self.gap *= .75
        self.index += 1
        self.issued += cmd
        return cmd


class Rally(play.Rally):
    def control(self,receipt,x,q,ref,rays):
        # CL338 overrides the whole outgoing phase. Do not compute commands
        # from an assumed reference after the recovery routine has taken over.
        if self.recovering:
            self.active = False
        return super().control(receipt,x,q,ref,rays)


def verify():
    files = {Path(__file__),ROOT/'PROTOCOL.md',play.ROOT/'PROTOCOL.md',Path(skill.__file__),
             Path(skill.interface.__file__),Path(skill.timing.__file__),Path(prior.__file__)}
    m = prior.job.motor.Motor(False)
    stride,lo,hi = m.limits[:,:5]
    record = []
    for slot in range(4):
        p = prior.ROOT/f'case-{slot}.json.gz'
        files.add(p)
        d = _read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        samples,train = prior.load(slot,files)
        for r,(i,j,uid,_,h,sign) in zip(d['rows'],samples,strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])
            q,u = prior.prior.read(m.observer,train,h,sign)
            for age,baseline in zip(skill.timing.AGES,r['commands'][:3],strict=True):
                a = Movement(u,60*q[2],m.limits)
                ref = np.array(h['ref'][:5])
                rates = []
                for t in range(len(u)):
                    cmd = a.step(ref,age)
                    rates.append(cmd)
                    ref = np.clip(ref+cmd*stride,lo,hi)
                np.testing.assert_array_equal(rates,baseline)
                v = skill.timing.repay(u,60*q[2],age)
                diff = (v-np.array(baseline)).cumsum(0)*stride
                record.append(dict(id=uid,leg=j,age=age,peak=float(abs(diff).max())))
    assert len(record)==408
    _write(ROOT/'verified.json',dict(record=record,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(len(record),np.median([r['peak'] for r in record]))


@contextmanager
def context():
    files = {Path(__file__),ROOT/'verified.json',play.ROOT/'PROTOCOL.md'}
    assert all(digest(k)==v for k,v in _read(ROOT/'verified.json')['pins'].items())
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.object(skill,'Movement',Movement),patch.multiple(play,ROOT=ROOT,_write=save,Rally=Rally),
          patch.object(audit,'ROOT',ROOT),play.context()):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    s = int(sys.argv[1])
    if s<0:
        verify()
    else:
        with context():
            if s<8:
                (game.run if s<4 else replay.run)(s%4)
            else:
                d = audit.report()
                d['pins']['scripts/continual/sync_limits.py'] = digest(__file__)
                _write(ROOT/'results.json',d)
                for k,v in d['stats'].items():
                    print(k,v['scores'],v['total'],v['zeros'],v['median'],v['blocks'],v['age0'],v['age16'])
                print(d['cpu'],d['carry'],d['within'])
