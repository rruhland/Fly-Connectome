"""Integrate optical clearance learning and verify public, sequential award timing."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt835_net_response as N, tt811_fresh_intercept as J
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

H,D,C,G = N.H,N.D,J.C,J.G
ROOT = Path('artifacts/tt836_clearance_memory')
PLAN = ROOT/'protocol.json'


class Memory(J.F.Clock):
    def __init__(self,role,state):
        super().__init__(role,state)
        self.height = H.V.Readout()
        self.seen = [0,0]
        if state and state.get('height'):
            self.height.inv = np.array(state['height']['inv'])
            self.height.w = np.array(state['height']['w'])
            self.seen = list(state['height']['seen'])

    def state(self):
        h = self.height
        fit = None if h.inv is None else dict(inv=h.inv.tolist(),w=h.w.tolist(),seen=self.seen.copy())
        return dict(super().state(),height=fit)

    def update(self,e,paid):
        # All modes keep the existing online clock. Only clearance learning varies.
        if e and e.get('clock'):
            c = e['clock']
            C.H.Clock.update(self,c['x'],c['target'],paid)
        r = (e or {}).get('net')
        if not r or r['sight'] is None or self.role in ('locked','physical'):
            return
        if self.role=='wins' and not paid or self.role=='faults' and paid:
            return
        self.height.learn(np.array(r['features']),np.clip(r['sight']-r['expected'],-.35,.35),paid)
        self.seen[int(paid)] += 1


def estimate(m,memory,x,q,prev,ref,d):
    _,path,off,_ = N.W.feature(m,x,q,prev,ref,d)
    z = N.B.H.C.strike(np.array(x)[None],m.mapper.predict(path)[None])[0]
    base = H.forecast(x,z)
    feature = np.r_[N.B.estimate(x,z)[1],(base-1.25)*4.]
    pred = base+memory.height.estimate(feature)
    return dict(expected=pred,base=base,radius=float(np.linalg.norm(off)),features=feature.tolist(),sight=None)


class Motor(D.Motor):
    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        if not isinstance(memory,Memory):
            return d,e
        r = estimate(self,memory,x,q,prev,ref,d)
        pred = r['base'] if memory.role=='physical' else r['expected']
        use = pred<H.CUT and r['radius']<.07 and memory.role!='observe'
        return (d+N.response(self,x,q,prev,ref,d)[0] if use else d),dict(e,net=dict(r,use=use))


def feedback(m,mem,choice,window,t):
    if not (choice or {}).get('net'):
        return
    r = choice['net']
    # Only label the movement actually executed. Recompute its features after
    # commitment, with no alternative scoring in the motor path.
    if r['use']:
        a,b = window['ticks'][9:11]
        x,body = b['x'],(b['q'],a['q'],b['ref'])
        d = m.policy.read(10,x)[0][10:]
        selected,e = m.readout(mem,x,*body,d)
        assert e['net']==r
        label = estimate(m,mem,x,*body,selected)
        r.update(features=label['features'],expected=label['expected'])
    r['sight'] = H.sight([(j,x) for j,x in window.get('outgoing',[]) if j<=t])


class Player(G.Player):
    def award(self,legal):
        if self.active:
            feedback(self.model,self.memory,self.active.get('choice'),self.windows[-1],self.tick-1)
        super().award(legal)


def verify(g,m,mem,live=False,labels=None):
    copy = Memory(mem.role,mem.state())
    trace = []
    for j,pt in enumerate(g['points']):
        for k,(w,c,out) in enumerate(zip(pt['windows'],pt['credit'],C.rally_outcomes(pt['events']),strict=True)):
            assert w['t']==c['onset'] and out['reward']==float(c['legal'])
            key = digest_json(copy.state())
            if live:
                assert w['memory']==key
            prev = np.array(w['pre'][-1]['q'])
            move = C.Motion(m,copy)
            for t,v in enumerate(w['ticks']):
                q = np.array(v['q'])
                u = move.step(t,v['x'],q,prev,np.array(v['ref']),m.limits)
                if u.tolist()!=pt['actions'][w['t']+t]:
                    assert not live
                    return
                prev = q
            choice = move.choice
            feedback(m,copy,choice,w,c['t'])
            r = (choice or {}).get('net')
            if live:
                assert choice==c['eligibility']
            elif (bool((choice or {}).get('slow'))!=bool((c['eligibility'] or {}).get('slow'))
                  or (r and r['use'])):
                return
            if labels is not None:
                a = next(labels)
                assert (a['i'],a['j'],a['k'],a['paid'])==(g['index'],j,k,c['legal'])
                assert (r is None)==(a['pred'] is None)
                if r:
                    assert r['sight']==a['y'] and r['expected']==a['pred'][-1]
                    assert r['radius']==a['radius']
            trace.append(dict(j=j,k=k,digest=key,legal=c['legal'],use=bool(r and r['use'])))
            copy.update(choice,c['legal'])
    return copy,trace


@contextmanager
def context():
    with J.context(),patch.object(J.T,'Player',Player):
        yield


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (N,H,D,C,J,G,J.T,J.F,C.H)]
    files += [Path(__file__),H.L.PLAN,H.PLAN,H.ROOT/'summary.json',H.ROOT/'rows.json.gz',
              D.PLAN,J.PLAN,D.ROOT/'summary.json',J.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Construct deployed feedback for TT834. Disable lift to audit all '
        'previous commands and optical clearance predictions. Start each panel '
        'with its own TT806 or TT811 actual timing state, carry clearance from '
        'earlier panels. Recompute the public target at the actual award. '
        'Only learn from a visible net approach by then. Preserve missing '
        'records. No prospective starts or new motor scores.',
        gate='Require exact actions, all TT834 carried predictions and usable '
        'labels, and clock memory at every historical panel boundary.'))


def run():
    for f in (PLAN,H.L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    now = process_time()
    m = Motor()
    summaries = [_read(d.ROOT/'summary.json') for d in (D,J)]
    labels = iter(_read(H.ROOT/'rows.json.gz'))
    starts,ends = [],[]
    height = None
    for n,group in enumerate(_read(H.L.PLAN)['sources']):
        root,role = (D.ROOT,D.NAMES[n]) if n<3 else (J.ROOT,'carry')
        expected = summaries[int(n==3)]['results'][role]['files']
        for i,f in enumerate(group):
            path = root/f'{role}-{i:02}.json.gz'
            assert _hash(path)==expected[i]
            rec = _read(path)
            if not i:
                mem = Memory('observe',dict(rec['start'],height=height))
                starts.append(mem.state())
            assert mem.state()==dict(rec['start'],height=mem.state()['height'])
            mem,trace = verify(_read(Path(f)),m,mem,labels=labels)
            height = mem.state()['height']
            assert mem.state()==dict(rec['end'],height=height)
        ends.append(mem.state())
        print(n,mem.n,mem.seen,flush=True)
    assert next(labels,None) is None
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),starts=starts,ends=ends,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
