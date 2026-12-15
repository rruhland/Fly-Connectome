"""CL148. Infer persistent bias from optical heading and the chosen command."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import landing_score as s
from .landing_score import Aim,DOSES,source,_read,_write,digest

ROOT = Path('artifacts/cl148_heading_context')
ROLES = ('carry','frozen','cold','reset','wins','faults','average','simple','known')
STATES = np.array([0,-1,1])


def heading(packets):
    if len(packets)<5:
        return np.nan
    x,y,_,vx,vy,_ = packets[4][1]
    assert vy>.85
    return x+vx*(.67-y)/vy


class Context(Aim):
    def __init__(self,role):
        super().__init__('carry' if role in ('average','known') else role)
        self.mode = role
        self.reset()

    def reset(self):
        self.p = np.array([1.,0.,0.])
        self.bias = 0.

    def feedback(self,forecast,dose,y,legal):
        if self.mode=='average':
            return super().feedback(forecast,dose,y,legal)
        if self.mode in ('frozen','known'):
            return
        self.p = .875*self.p+.125/3
        use = np.isfinite(y) and self.mode!=('faults' if legal else 'wins')
        if use:
            base,gain = self.predict(forecast)
            z = (y-base-gain*(dose+STATES))/.14
            self.p *= .9*np.exp(-.5*z*z)/(.14*np.sqrt(2*np.pi))+.1/2.5
            self.p /= self.p.sum()
            if self.mode=='cold':
                self.fit(forecast,dose+STATES[self.p.argmax()],y)
        self.bias = self.predict(forecast)[1]*STATES[self.p.argmax()]


def play(d,ids,plan,role,shift,sign):
    player = Context(role)
    if role not in ('cold','simple'):
        for i,r in zip(ids[:16],plan,strict=True):
            player.fit(d['forecast'][i],r,d['heading'][i,DOSES.index(r)])
    trace = []
    for t,i in enumerate(ids[16:]):
        x = d['forecast'][i]
        offset = shift*(1,-1,0)[t//8]
        if role=='known':
            player.bias = player.predict(x)[1]*offset
        if role=='reset' and t%4==0:
            player.reset()
        goal = sign*(-1)**(t//4)
        r = (1,-1,0)[t] if role=='cold' and t<3 else player.choose(x,goal)
        before = player.bias
        a = DOSES.index(r+offset)
        paid = d['outcome'][i,0,a]
        y = d['heading'][i,a]
        player.feedback(x,r,y,paid)
        target = paid and (d['landing'][i,a,0]>=0.)==(goal>0)
        trace.append([r,paid,target,d['outcome'][i,:,a].all(),np.isfinite(y),before])
    return np.array(trace)


def limits(d,ids):
    # For a requested side compare the best single command over signs to separate choices.
    side = np.where(d['landing'][ids,:5,0]>=0,1,-1)*d['outcome'][ids,0,:5]
    take = np.array([[DOSES.index(r+offset) for r in STATES] for offset in (-1,1)])
    paid = side[:,take,None]==np.array([-1,1])
    shared = paid.mean(1).max(1).mean(-1)
    separate = paid.max(2).mean((1,2))
    return dict(shared=float(shared.sum()),separate=float(separate.sum()),
                conflicts=int((shared<separate).sum()),extra=(separate-shared).tolist())


def report():
    d,proof = source.load()
    assert proof==_read(source.ROOT/'results.json')
    old = s.ROOT/'results.json'
    prev = _read(old)
    assert all(digest(k)==v for k,v in prev['pins'].items())
    data = {}
    for slot in range(4):
        for r in _read(source.ROOT/f'packet-{slot}.json')['rows']:
            data[r['launch']] = [heading(v['packets']) for v in r['obs']]
    d['heading'] = np.stack([data[k] for k in d['launch']])
    with patch.multiple(s,play=play,ROLES=ROLES):
        out,trace = s.evaluate(d)
    assert out['plans']==prev['plans']
    for k,stream in enumerate(out['streams']):
        assert stream['launch']==prev['streams'][k]['launch']
        ids = np.flatnonzero(d['index'][:,3]//2==k)[16:32]
        stream['limits'] = limits(d,ids)
    return out,trace


if __name__=='__main__':
    start = process_time()
    out,trace = report()
    path = ROOT/'choices.npz'
    np.savez_compressed(path,trace=trace)
    files = [Path(__file__),s.ROOT/'results.json',path,ROOT/'PROTOCOL.md']
    out.update(cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    _write(ROOT/'results.json',out)
    print(out['passed'],out['cpu'])
    for stream in out['streams']:
        print(stream['limits'],stream['gates'])
        for role in ROLES:
            print(role,*[tuple(round(stream['blocks'][k][role][v],2) for v in ('legal','target'))
                         for k in ('shifted','early','return','neutral')])
