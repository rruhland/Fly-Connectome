"""Reconstruct the advantage with an independent Cholesky solve and verify games."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)

from . import tt2290_live_relative as study
from .tt4_transfer_trial import _read,_write

ROOT,J = study.ROOT,study.J
H = J.A.H


class Check(H.Check):
    def choose(self,q,records=None):
        _,v = super().choose(q,records)
        return int(v[1]-v[0]>.05),v


def report():
    files = [Path(__file__),Path(study.__file__),Path(J.__file__),ROOT/'sources.json.gz']
    games,panels,traces = {},{},{}
    online = _read(ROOT/'relative/online/protocol.json')
    for role in study.ROLES:
        root,mode,actor = study.role_info(role)
        p = _read(root/mode/'protocol.json')
        assert p['deck']==online['deck'] and p['start']==online['start']
        assert p['mode']==mode and p['arm']==role
        checker = H.Check if role=='original' else Check
        with patch.object(H,'Check',checker):
            games[role],panels[role],paths = J.panel(mode,root)
        files.extend(paths)
        if mode!='frozen':
            with patch.object(study.A.study,'Credit',actor):
                traces[role] = study.A.feedback(games[role],mode)
    paired = {r:J.A.A.J.differences(games['online'],games[r]) for r in study.ROLES[1:]}
    net = {r:sum(x['net'] for x in changes if x['actions'][0]!=x['actions'][1])
           for r,changes in paired.items()}
    summary = {r:v['summary']['stats'] for r,v in panels.items()}
    a,b = summary['online'],summary['original']
    partner = panels['online']['summary']['rate']>=.99
    credit = {r:partner and net[r]>0 and a['total']>summary[r]['total'] for r in paired}
    credit['original'] &= net['original']>=2 and a['median']>=b['median'] and a['zeros']<=b['zeros']
    return dict(pins=J.F.W.T.G.B.A.pins(files),panels=panels,paired=paired,net=net,
                feedback=traces,credit=credit,partner=panels['online']['passed'])


if __name__=='__main__':
    s = report()
    _write(ROOT/'summary.json',s)
    for k,p in s['panels'].items():
        print(k,p['summary']['stats'],p['summary']['rate'],p['groups']['large_drop'])
    print(s['net'],s['credit'],s['partner'])
