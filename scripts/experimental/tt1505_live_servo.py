"""Test the context-weighted target and wrist servo through subsequent physical replies."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import tt1504_coverage as C, tt1503_spinning_audit as W
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1505_live_servo')
L,S = C.L,C.S
MODES = {'target':0,'servo':1}


def design():
    ROOT.mkdir(exist_ok=True)
    rows = _read(S.ROOT/'summary.json')['rows']
    s = _read(C.ROOT/'summary.json')
    assert s['legal'][3]==s['legal'][5]==3
    for mode,j in MODES.items():
        folder = ROOT/mode
        folder.mkdir()
        p = _read(L.PLAN)
        with np.load(L.BANK) as b:
            y = np.c_[b['y'][:,0],[r['legal'][j] for r in rows]]
            np.savez_compressed(folder/'policy.npz',x=b['x'],y=y,params=_read(S.PLAN)['params'],
                                coef=S.R.Arm().coef,feedback=bool(j))
        files = [Path(m.__file__) for m in (S,L,W,C)]
        files.extend([Path(__file__),folder/'policy.npz',C.ROOT/'summary.json',S.ROOT/'summary.json',
                      S.PLAN,S.R.MODEL,L.PLAN,L.BANK,L.ROOT/'prior.json',W.ROOT/'summary.json'])
        p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
        p.update(roles=['fixed'],mode=mode,method='Reuse the TT1502 prior comparison. '
            'Test both direct TT1515 options in complete games, using only TT1473 '
            'practice awards with TT1501 paired weighting. Earlier eight TT1504 '
            'fast side cases are now known. Only after a public legal return '
            'in this point. Keep separate prior motor memory across all twelve '
            'assignments, learned wing readout fixed. Check first matched saves '
            'on the original physical arrival and subsequent returns through '
            'arm loss. Reissue all controls. Historical replication and extension.',
            gate='Seek two net first matched gains with at least two total gains, '
            'no median loss, no new immediate failure and >=99% opponent replies. '
            'Test on a different panel before considering any adoption.')
        _write(folder/'protocol.json',p)


class Select(L.H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if not j:
            active = self.m.has_return if self.m.recheck is None else next(self.m.prior_returns)
            self.wing_choice = 0
            if active and x is not None and L.T.D.B.family(x)!='other':
                self.wing_choice = L.pick(self.bank,self.fixed,x,q)
            if self.wing_choice:
                if self.m.recheck is not None:
                    next(self.m.recheck)
                self.reflex_drive,self.reflex_gain = S.program(x,limits,self.bank['coef'],
                    self.bank['params'][self.wing_choice-1],bool(self.bank['feedback']))
        if not self.wing_choice:
            return super().step(j,x,q,prev,ref,limits)
        self.choice = dict(wing_servo=self.wing_choice,clock=None,slow=False)
        if j>=32:
            return np.zeros(6)
        return S.action(self.reflex_drive[0,j],self.reflex_gain,q,prev,ref)


def run(mode,slot):
    folder = ROOT/mode
    with patch.multiple(L,ROOT=folder,PLAN=folder/'protocol.json',BANK=folder/'policy.npz',Select=Select):
        L.run('fixed',slot)


def witness(mode):
    folder = ROOT/mode
    info = SimpleNamespace(ROOT=folder,PLAN=folder/'protocol.json')
    with patch.multiple(L,ROOT=folder,PLAN=info.PLAN),patch.multiple(W,ROOT=folder/'replay',ROLES={'fixed':info}):
        W.witness('fixed')


def report(mode):
    folder = ROOT/mode
    info = SimpleNamespace(ROOT=folder,PLAN=folder/'protocol.json')
    a,prior = W.collect('prior')
    with patch.multiple(L,ROOT=folder,PLAN=info.PLAN),patch.multiple(W,ROOT=folder/'replay',ROLES={'fixed':info}):
        b,s = W.collect('fixed')
    with np.load(folder/'policy.npz') as f:
        bank = dict(f)
    center = _read(info.PLAN)['fixed']
    visits = []
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        assert L.H.H.base.opening(u)==L.H.H.base.opening(v)
        for j,pt in enumerate(v['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                t = w['ticks'][0]
                use = k and L.T.D.B.family(t['x'])!='other'
                pick = L.pick(bank,center,t['x'],t['q']) if use else 0
                assert pick==(c['eligibility'] or {}).get('wing_servo',0)
                if not pick:
                    continue
                old = None
                if j<len(u['points']):
                    p = u['points'][j]
                    if (k<len(p['windows']) and pt['shot']==p['shot'] and p['actions'][:w['t']]==pt['actions'][:w['t']]
                        and p['windows'][k]['pre']==w['pre'] and p['windows'][k]['ticks'][0]==t):
                        old = p['credit'][k]['legal']
                visits.append(dict(i=i,j=j,k=k,choice=pick,prior=old,paid=c['legal'],
                          follow=[q['legal'] for q in pt['credit'][k+1:]]))
    matched = [v for v in visits if v['prior'] is not None]
    assert len({v['i'] for v in matched})==len(matched)
    net = sum(int(v['paid'])-int(v['prior']) for v in matched)
    x,y = prior['stats'],s['stats']
    ok = (net>=2 and y['total']>=x['total']+2 and y['median']>=x['median']
          and all(r==0 or t>0 for r,t in zip(x['scores'],y['scores'])) and s['rate']>=.99)
    _write(folder/'summary.json',dict(protocol=_hash(info.PLAN),prior=prior,changed=s,
                                    visits=visits,net=net,passed=ok))
    print(mode,y,visits,net,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
