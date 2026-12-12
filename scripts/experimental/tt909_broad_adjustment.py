"""Change only the TT873 readout, keeping its broader partner and actual games."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt873_extended_games as B, tt892_fresh_adjustment as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt909_broad_adjustment')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    pins = p['pins']
    pins.update(_read(C.Q.PLAN)['pins'])
    files = [Path(__file__),Path(C.Q.__file__),Path(B.__file__),B.PLAN,B.ROOT/'summary.json',
             C.Q.PLAN,C.Q.PRIOR,Path(C.A.__file__)]
    files += [B.path(i) for i in range(B.N)]
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(rule=_read(C.Q.PRIOR)['rule'],method=p['method']+' '
        'Repeat with TT888 readout only from identical start. No TT892 '
        'or right or high training. Historical TT873 results known.',
        comparison='Keep original breadth gate. Measure matched first '
        'differences. Require positive net first saves, no opening win '
        'lost and at least 10 additional legal returns to claim benefit '
        'on this partner even if it falls short of the required median.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'game-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    with (patch.multiple(B,ROOT=ROOT,PLAN=PLAN),
          patch.object(B.E,'motor',lambda role:C.Q.Motor(p['rule']))):
        B.run()
    s = _read(ROOT/'summary.json')
    base = _read(B.ROOT/'summary.json')
    changes = []
    for i in range(B.N):
        assert _hash(B.path(i))==base['files'][i]
        a,b = _read(path(i)),_read(B.path(i))
        if i==0:
            assert a['start']==b['start']
        r = C.A.first(dict(a,index=i),b)
        if r:
            changes.append(r)
    net = sum(int(a['legal'][0])-int(a['legal'][1]) for a in changes if a['matched'])
    lost = sum(a['legal']==[False,True] and a['k']==0 and a['j']==0 for a in changes)
    delta = s['stats']['total']-base['stats']['total']
    ok = net>0 and lost==0 and delta>=10
    print(net,lost,delta,ok)
    _write(ROOT/'comparison.json',dict(protocol=_hash(PLAN),report=_hash(ROOT/'summary.json'),
        changes=changes,net=net,opening_loss=lost,delta=delta,benefit=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
