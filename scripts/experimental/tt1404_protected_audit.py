"""Check every earlier-memory decision and all awards on three mixed rosters."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np

from . import tt1403_protected_games as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1404_protected_audit')
Q,W = A.Q,A.Q.W


def decisions(source,bank,role):
    choices = []
    for i,g,f in W.roster(role):
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                packet = w['ticks'][0]
                x = packet['x']
                used = bool((c['eligibility'] or {}).get('low_block'))
                if A.E.D.left(x):
                    y = A.votes(bank,x,packet['q'])
                    assert used==(role=='fixed' and y<3)
                    choices.append(dict(i=i,j=j,k=k,votes=y,used=used,paid=c['legal']))
                else:
                    assert not used
    return choices


def run(label):
    root = ROOT/label
    root.mkdir(parents=True,exist_ok=True)
    source = A.PANELS[label]
    dest = A.ROOT/label
    active = SimpleNamespace(PLAN=dest/'protocol.json',ROOT=dest)
    roles = {'prior':source,'fixed':active}
    assert _read(active.PLAN)['deck']==_read(source.PLAN)['deck']
    with (patch.object(A.H.H,'S',source.S),patch.multiple(W,ROOT=root,ROLES=roles),
          patch.multiple(Q,ROOT=root,ROLES=roles),np.load(A.BANK) as data):
        W.witness('fixed')
        Q.check()
        table = {r:decisions(source,dict(data),r) for r in roles}
    _write(root/'decisions.json',dict(table=table,summary=_hash(root/'summary.json'),
           memory=_hash(A.BANK),checker=_hash(Path(__file__))))


def report():
    rows = []
    for label in A.PANELS:
        root = ROOT/label
        d = _read(root/'decisions.json')
        assert d['checker']==_hash(Path(__file__)) and d['summary']==_hash(root/'summary.json')
        s = _read(root/'summary.json')
        a,b = [s['results'][r] for r in ('prior','fixed')]
        t = _read(root/'fixed.json')
        lost = sum(bool(r['first'] and r['first']['same'] and r['first']['prior'] and
                        not r['first']['fixed']) for r in s['rows'])
        row = dict(panel=label,decisions=_hash(root/'decisions.json'),
                   net=s['net'],lost=lost,steps=t['commands'],contacts=t['contacts'],
                   gain=b['stats']['total']-a['stats']['total'],
                   zeros=b['stats']['zeros']-a['stats']['zeros'],
                   median=b['stats']['median']-a['stats']['median'],rate=b['rate'])
        rows.append(row)
    passed = (sum(r['gain']>0 for r in rows)>=2 and all(not r['lost'] and r['zeros']<=0
              and r['median']>=0 and r['rate']>=.99 for r in rows))
    print(rows,passed)
    _write(ROOT/'summary.json',dict(rows=rows,passed=passed))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
