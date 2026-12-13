"""Start a fresh court per reissue and compare first matched choices."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2262_low_controls as C, tt2261_low_audit as J
from .tt4_transfer_trial import _read,_write

ROOT = C.ROOT


def witness(role):
    assert role in C.ROLES
    with J.study(ROOT):
        J.F.witness(role)


def report():
    files = [Path(__file__),Path(J.__file__),Path(C.__file__),J.ROOT/'summary.json']
    games = {}
    panels = {}
    for role in ('online',*C.ROLES):
        root = J.Z.ROOT if role=='online' else ROOT
        games[role],panels[role],paths = J.panel(role,root)
        files.extend(paths)
    assert panels['online']=={k:v for k,v in _read(J.ROOT/'summary.json').items() if k!='pins'}
    paired = {r:J.A.A.J.differences(games['online'],games[r]) for r in C.ROLES}
    net = {r:sum(x['net'] for x in changes if x['actions'][0]!=x['actions'][1])
           for r,changes in paired.items()}
    totals = {r:v['summary']['stats']['total'] for r,v in panels.items()}
    passed = net['prior']>=2 and net['frozen']>0 and all(totals['online']>totals[r] for r in C.ROLES)
    return dict(pins=J.F.W.T.G.B.A.pins(files),panels=panels,paired=paired,net=net,passed=passed)


def review():
    s = report()
    _write(ROOT/'summary.json',s)
    for k,p in s['panels'].items():
        print(k,p['summary']['stats'],p['summary']['rate'],p['groups']['large_drop'])
    print(s['net'],s['passed'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
