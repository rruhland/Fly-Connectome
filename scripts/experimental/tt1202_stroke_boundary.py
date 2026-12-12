"""Validate committed stroke commands and independent outcomes, excluding later recovery."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1201_direct_switch as P
from .tt4_transfer_trial import _read,_write,_hash

N,A,H,C = P.N,P.A,P.H,P.C
ROOT = Path('artifacts/tt1202_stroke_boundary')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(P.__file__),P.PLAN,*sorted(P.ROOT.glob('base-*.json.gz'))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT1201 stopped its control at case six. The final compared '
        'tick +29 was the start of recovery, six ticks after native '
        'separation. The isolated single-response teacher holds instead '
        'of recovering. Keep all original roles and files. Complete '
        'missing controls with the original runner function. Check all '
        'baseline actions in each recorded stroke window, require all '
        'differences after the end of a window to follow verified racket '
        'separation. Log every such difference. Preserve full native '
        'reissue and compare every original legal or failed award.'))


def run(slot):
    p = _read(P.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    H.S.C.worker([int(slot)])
    a = H.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = N.T.motor('prior')
    rows = []
    for i,r in enumerate(C.material()):
        c = r['case']
        assert c==p['cases'][i]
        pt = _read(Path(c['origin']))['points'][c['point']]
        e = pt['credit'][c['leg']]['eligibility']
        model = m.early if e.get('early') else m.extra if H.high(r['history'][-1]['x']) else m
        f = P.ROOT/f'base-{i:02}.json.gz'
        if not f.exists():
            def old_point(path):
                return {'point':pt} if str(path)==c['origin'] else _read(path)
            with (H.S.C.NEAR.local.partner.enabled([]),H.P.broadened(a),
                  patch.object(H.S.M.C.core,'draw',H.P.draw),N.S.enabled(a),
                  patch.object(A,'_read',old_point),patch.object(H,'high',lambda x:x[4]<-.85)):
                z = A.trial(model,r)
            _write(f,dict(protocol=_hash(P.PLAN),continued=_hash(PLAN),i=i,role='base',ids=[],**z))
        z = _read(f)
        assert z['protocol']==_hash(P.PLAN) and z['replay']['legal']==c['paid'] and z['release']==e['release']
        start = r['onset']+10
        stop = len(pt['windows'][c['leg']]['ticks'])
        diff = [j+10 for j,u in enumerate(z['tape']) if u!=pt['actions'][start+j]]
        if diff:
            assert min(diff)>=stop
            assert any(ev['kind']=='separation' and ev.get('collider')=='learner_racket'
                       and start<=ev['step']<=r['onset']+min(diff) for ev in pt['events'])
        rows.append(dict(i=i,source=_hash(f),stop=stop,changed=diff))
        print(i,stop,diff,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))
    P.report()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
