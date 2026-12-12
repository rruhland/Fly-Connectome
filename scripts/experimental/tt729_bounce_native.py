"""Native replication of the causal delayed reflex on exactly the TT727 openings."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import tt728_bounce_reflex as B
from .tt4_transfer_trial import _read,_write,_hash

P,M,A,S,J = B.P,B.P.M,B.P.A,B.P.S,B.P.J
ROOT = Path('artifacts/tt729_bounce_native')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    p = P.check()
    src = B.ROOT/'summary.json'
    assert _read(src)['results']['advance']
    files = [Path(__file__),Path(B.__file__),Path(P.__file__),B.MODEL,B.PLAN,src,P.PLAN,
             P.ROOT/'summary.json',*[P.path(i) for i in P.COHORT]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=p['cases'],method='Use TT728 frozen five-tick response in real TT478 play through '
        'the first opening award. Unmodified through cue +4. Trigger at +5 on a rising estimate '
        'or +6 otherwise. Read only live public encoder, reference and camera. TT723 reference '
        'method for the remaining preparation. Actual feedback through the TT655 finish. '
        'Archive and reissue every resulting signed tape from the first cue. Verify prefix, '
        'forecast, incoming ball and action. The 48 physical baselines are known from TT727 '
        'and the modeled results have been seen. No selection among physical candidates.',
        gate='Require >=3 net gains with <=1 spoiled opening vs ordinary and beat TT726 '
        'mixture on TT727. Only then test complete games. Independent of this intervention '
        'report how many actual changes were predicted by rehearsal.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    return p


def player(fit):
    class Bounce(P.Player):
        def command(self,x,q,ref,stride,lo,hi):
            if self.active is not None:
                j = self.tick-self.active['start']
                if j==5:
                    self.fire = 5 if x is not None and x[5]>0 else 6
                if j in (5,6) and self.fire==j:
                    if x is None or x[4]>=-.85:
                        raise ValueError('missing active sight')
                    p = fit['bounce']
                    t = B.crossing(x)
                    f = np.r_[t,abs(t[1]),abs(x[3]),ref[:5]-q[:5]]
                    k = np.r_[1.,np.tanh((f-p['mean'])/p['scale'])]
                    w = np.tanh((k@p['w'])/.2)
                    w /= max(1.,np.abs(w).sum())
                    self.shift[j:] = w@B.T.U.probes()[2:4,5,:]
            return super().command(x,q,ref,stride,lo,hi)
    return Bounce


def path(i):
    return ROOT/f'opening-{i:03}.json.gz'


def run(part):
    p = check()
    S.C.worker([part])
    fit = _read(B.MODEL)
    with np.load(M.BANK) as z:
        model = M.Model(z)
    cls = player(fit)
    for c in p['cases'][part::4]:
        i = c['i']
        f = path(i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        j,pt = J.opening(i)
        assert c['point']==j and pt['card']['id']==c['id']
        action = np.zeros((10,5))
        with (patch.object(P,'Player',cls),patch.object(S.M.C.core,'draw',A.DRAW),
              S.C.NEAR.local.partner.enabled([])):
            v = P.play(pt,c['arrival'],model,action)
        ref = _read(P.path(i))['results'][0]
        fire = B.when(v['history'])
        assert ref['history'][:15+fire]==v['history'][:15+fire]
        assert ref['approach'][:fire]==v['approach'][:fire]
        np.testing.assert_array_equal(action,B.shift(v['history'][:15+fire],fit,'bounce'))
        _write(f,dict(protocol=_hash(PLAN),case=c,result=v,fire=fire,action=action.tolist(),cpu=process_time()-start))
        print(i,ref['legal'],v['legal'],flush=True)


def report():
    p = check()
    y,ids,cpu = [],[],0.
    for c in p['cases']:
        r = _read(path(c['i']))
        assert r['protocol']==_hash(PLAN) and r['case']==c and r['result']['replayed']
        old = _read(P.path(c['i']))
        y.append([old['stock']]+[v['legal'] for v in old['results']]+[r['result']['legal']])
        ids.append(r['fire'])
        cpu += r['cpu']
    z = np.array(y)
    a,b,m,v = z.T
    s = np.array(_read(B.ROOT/'summary.json')['grades'])[:,:2,1].astype(bool)
    gain,loss = ~b&v,b&~v
    out = dict(legal=z.sum(0).tolist(),gain=int(gain.sum()),loss=int(loss.sum()),
               predicted_gains=int(sum(gain&~s[:,0]&s[:,1])),model_correct=int(sum(v==s[:,1])),
               delayed=ids.count(6),cpu=cpu,advance=bool(sum(v)>=sum(b)+3 and sum(loss)<=1 and sum(v)>sum(m)))
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=out,files=[_hash(path(i)) for i in P.COHORT]))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
