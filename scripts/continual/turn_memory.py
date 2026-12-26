"""CL1592. Recursive response learning for commands and cross-joint turn events."""
from copy import deepcopy
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from . import cross_axis, arm_profile as arm, position_play as source
from .cross_axis import STEP

ROOT = Path('artifacts/cl1592_turn_memory')
PRIOR = ROOT.parent/'cl1406_servo_distribution/results.json'
MODES = ('ordinary','carry','reset','fixed','subtract')
LAGS = 12


class Memory:
    """Joint ridge fit with the prior command filter and a zero transient prior."""
    def __init__(self,extra=True):
        held = json.loads(arm.PRIOR.read_bytes())['broad']
        n = 24+int(extra)*3*3*LAGS
        self.w = np.zeros(n)
        self.w[:24] = held['mean']
        self.p = np.eye(n)*STEP**2
        self.p[:24,:24] = held['P']
        self.extra = extra
        self.begin()

    def begin(self):
        self.u = np.zeros(3)
        self.last = self.x = None
        self.run = np.zeros(3)
        self.taps = np.zeros((3,8))
        self.events = np.zeros((LAGS,3))

    def read(self,u,q,learn=True):
        u,q = np.array(u),np.array(q)
        if self.x is not None and learn and self.x.any():
            x = self.x
            gain = self.p@x.T
            gain = np.linalg.solve(np.eye(3)+x@gain,gain.T).T
            self.w += gain@(q-self.last-x@self.w)
            self.p -= gain@(x@self.p)
        du = u-self.u
        sign = np.sign(du)
        ended = np.sign(self.run)*sign<=0
        self.events[1:] = self.events[:-1].copy()
        self.events[0] = np.where(ended & (abs(self.run)>=2),np.sign(self.run),0.)
        self.run = np.where(ended,sign,self.run+sign)
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = du
        x = (np.eye(3)[:,:,None]*self.taps[:,None,:]).reshape(3,24)
        if self.extra:
            x = np.column_stack((x,np.kron(np.eye(3),self.events.ravel())))
        self.u,self.last,self.x = u,q,x
        direct = x[:,:24]@self.w[:24]
        transient = x[:,24:]@self.w[24:]
        return direct+transient,direct-transient


def sequence(group,tapes,start):
    regular = Memory(False)
    ongoing = Memory()
    out = []
    for j,(key,tape) in enumerate(tapes):
        if j==start:
            fixed = deepcopy(ongoing)
        regular.begin()
        ongoing.begin()
        empty = Memory()
        if j>=start:
            fixed.begin()
        old = prev = None
        for i,(_,u,q) in enumerate(tape):
            if i and j>=start:
                out.append(dict(group=group,offer=j-start,key=key,i=i,
                   held=held,velocity=velocity.tolist(),change=((np.array(q)-prev)/STEP).tolist(),
                   estimates=(np.stack(pred)/STEP).tolist()))
            velocity = (np.array(q)-prev)/STEP if i else np.zeros(3)
            held = bool(i and np.array_equal(u,old))
            a,_ = regular.read(u,q)
            b,reverse = ongoing.read(u,q)
            if j>=start:
                pred = (a,b,empty.read(u,q)[0],fixed.read(u,q,False)[0],reverse)
            prev,old = np.array(q),np.array(u)
    return out


def score(rows):
    y = np.array([r['change'] for r in rows])
    prev = np.array([r['velocity'] for r in rows])
    p = np.array([r['estimates'] for r in rows])
    eligible = abs(np.rint(prev))>=2
    actual = (y*prev<0)&(abs(np.rint(y))>=2)&eligible
    held = np.array([r['held'] for r in rows])[:,None]
    report = dict(n=len(rows),eligible=int(eligible.sum()),turns=int(actual.sum()),
                  on_hold=int((actual&held).sum()))
    for i,name in enumerate(MODES):
        error = abs(p[:,i]-y)*STEP
        calls = (p[:,i]*prev<0)&(abs(p[:,i])>=2)&eligible
        report[name] = dict(mae=float(error.mean()),axes=error.mean(0).tolist(),
            held=float(error[held[:,0]].mean()) if held.any() else None,
            correct=int((actual&calls).sum()),false=int((calls&~actual).sum()),
            held_correct=int((actual&calls&held).sum()))
    return report


def sim(panel,files):
    out = []
    for g in range(4):
        p = source.path(g,'mixed',panel)
        files.append(p)
        tapes = []
        for r in json.loads(gzip.decompress(p.read_bytes()))[:-1]:
            origin = np.array(r['prefix']['origin'][1:4])
            data = [(t['obs']['now'],np.array(t['issued'][1:4])-origin,t['encoder'])
                    for t in r['trace'] if t['started']]
            tapes.append((r['seed'],data))
        out.extend(sequence(g,tapes,1))
    return out


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',PRIOR,arm.PRIOR,Path(arm.__file__),
             Path(arm.logs.__file__),Path(cross_axis.__file__),Path(source.__file__)]
    raw = arm.logs.recorded()
    ref = json.loads(PRIOR.read_bytes())
    digest = sha256(raw.encode()).hexdigest()
    assert digest==ref['digest']
    rows = {'desk':sequence(0,list(arm.logs.read(StringIO(raw))),10)}
    for panel in ('base','carry'):
        rows[panel] = sim(panel,files)
    stats = {}
    for name,items in rows.items():
        first = {}
        for r in items:
            first.setdefault(r['group'],r['key'])
        stats[name] = {k:score(x) for k,x in [('all',items),('first',[r for r in items if r['key']==first[r['group']]]),
                   ('opening',[r for r in items if r['i']<=5])]}
        print(name,stats[name]['all'],flush=True)
    reference = ref['sets']['resumed']['rows']
    for r,old in zip(rows['desk'],np.array(reference,dtype=object).reshape(-1,3),strict=True):
        assert all(v['id']==r['key'] and v['t']==r['i'] and v['held']==r['held'] for v in old)
        np.testing.assert_allclose(r['change'],[v['change'] for v in old],atol=1.e-8)
    pins = source.fit.src.pins(files)
    pins[arm.logs.SOURCE] = digest
    result = dict(pins=pins,rows=rows,stats=stats,cpu=source.job.base.cpu())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
