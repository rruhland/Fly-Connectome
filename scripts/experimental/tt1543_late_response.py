"""Can stronger learned exit calibration handle new rapid games?"""
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
from . import tt1542_committed_exit as Q
from .tt4_transfer_trial import _read,_write,_hash

N = Q.G.H.N
L,W = N.L,N.W
H,E = L.H,Q.G.E
ROOT = Path('artifacts/tt1543_late_response')
PLAN = ROOT/'protocol.json'
NSTART = 12


def design():
    ROOT.mkdir()
    src = Q.ROOT/'summary.json'
    assert _read(src)['stats']['transfer']['saved'][4]==3
    p = _read(L.O.PLAN)
    with patch.multiple(L.F.A,ROOT=ROOT,SEED=15431212,N=NSTART):
        deck,n,sources = L.F.A.allocate()
    for f in (N.PLAN,L.PLAN):
        prev = _read(f)['deck']['fingerprints']
        for key in ('keys','values'):
            assert set(getattr(prev,key)()).isdisjoint(getattr(deck['fingerprints'],key)())
    _write(ROOT/'sources.json.gz',sources)
    files = [Path(m.__file__) for m in (H,H.T,L,Q,N,W,E,E.B,L.F.A,L.O.S,W.W)]
    files += [Path(__file__),E.MODEL,Q.PLAN,src,N.PLAN,L.PLAN,L.O.PLAN,ROOT/'sources.json.gz']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.pop('spin_gate',None)
    p.update(deck=deck,allocator_files=n,roles=['prior','fixed'],indices=list(range(NSTART)),fixed=1.6,
        method='Twelve new TT1366 games, separate TT994 online memory from the same '
        'endpoint. After an earlier public legal return in this point only, on an '
        'eligible +10 motion issue 1.6 times the learned TT1001 correction under its '
        'existing margin rule. Same rate limits, no simulated queries. Withhold '
        'credit from displaced finish. Chosen after historical isolated gains '
        'with this dose on TT1502 and TT1507. No tuning on this panel. Full '
        'native reissue and public command check. Development only.',
        gate='At least two net matched saves, total improves by >=2, median '
        'not lower, no new immediate failures, partner answers >=99%.')
    _write(PLAN,p)


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            self.continuing = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.edit = None
        u = super().step(j,x,q,prev,ref,limits)
        if j==10 and self.continuing:
            p = E.B.gesture(self.m,self,x,q,prev,ref)
            if p is not None:
                c,_ = E.target(p,self.m.models)
                if np.any(c):
                    self.edit = self.fixed*c
                    drive = np.array(p['drive'])+np.einsum('i,ijk->jk',self.edit,p['basis'])
                    if self.route and self.route['use']:
                        self.block = drive
                    else:
                        self.d = self.d.copy()
                        self.d[10:] = drive
                    u = self.m.actor.act('optical',drive[0],q,prev,ref,limits)
        if self.edit is not None:
            self.choice = dict(late_response=self.edit.tolist(),clock=None,slow=False)
        return u


@contextmanager
def study():
    roles = {k:SimpleNamespace(ROOT=ROOT,PLAN=PLAN) for k in ('prior','fixed')}
    with (patch.multiple(L,ROOT=ROOT,PLAN=PLAN,Select=Select),
          patch.multiple(W,ROOT=ROOT/'replay',ROLES=roles)):
        yield


def run(role,slot):
    with study():
        L.run(role,slot)


def witness(role):
    with study():
        W.witness(role)


def compare(before,after):
    rows = []
    for i,(g,h) in enumerate(zip(before,after,strict=True)):
        assert H.H.base.opening(g)==H.H.base.opening(h)
        first = True
        for j,p in enumerate(h['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                if 'late_response' not in (c['eligibility'] or {}):
                    continue
                assert k and p['credit'][k-1]['legal']
                old = None
                if j<len(g['points']):
                    q = g['points'][j]
                    end = w['t']+10
                    if (k<len(q['windows']) and p['shot']==q['shot'] and p['actions'][:end]==q['actions'][:end]
                        and q['windows'][k]['pre']==w['pre'] and q['windows'][k]['ticks'][:11]==w['ticks'][:11]):
                        old = q['credit'][k]['legal']
                rows.append(dict(i=i,j=j,k=k,first=first,prior=old,paid=c['legal'],
                                 follow=[v['legal'] for v in p['credit'][k+1:]]))
                first = False
    return rows


def report():
    with study():
        a,b = W.collect('prior')
        c,d = W.collect('fixed')
    v = compare(a,c)
    matched = [r for r in v if r['first'] and r['prior'] is not None]
    net = sum(int(r['paid'])-int(r['prior']) for r in matched)
    x,y = b['stats'],d['stats']
    ok = (net>=2 and y['total']>=x['total']+2 and y['median']>=x['median']
          and all(not i or j>0 for i,j in zip(x['scores'],y['scores'])) and d['rate']>=.99)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),prior=b,changed=d,visits=v,net=net,passed=ok))
    print(x,y,v,net,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
