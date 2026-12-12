"""Practice reward for the actual bounce, including played net cords."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt947_arena_practice as Q
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt948_practice_award')
PLAN = ROOT/'protocol.json'
L = Q.L
base_inject,base_compile = L.F.inject,L.compiled


def inject(src):
    code = base_inject(src)
    # Continue the physical contact with the net. A net cord alone does
    # not decide the rally. Stop on the same first legal far-side bounce.
    for old,new in [
        ('else if (landed && geom != net)', 'else if (geom == net) continue; else if (landed)'),
        ('land_y = y;', 'land_y = y; best = 0.; fault = true; break;'),
        ('if (landed && net_crossed && std::isfinite(best) && clearance >= 0.0)',
         'if (landed && net_crossed && std::isfinite(best))')]:
        assert code.count(old)==1
        code = code.replace(old,new)
    return code


@lru_cache(maxsize=1)
def compiled():
    with patch.object(L.F,'inject',inject):
        return base_compile.__wrapped__()


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Q.PLAN)
    s = _read(Q.ROOT/'summary.json')
    assert not s['advance'] and s['original']==27 and s['tapes']==39
    files = [Path(__file__),Q.PLAN,Q.ROOT/'summary.json',L.F.CPP]
    cords = []
    for i,b in enumerate(p['jobs']):
        f = Q.path(i)
        assert _hash(f)==s['files'][i]
        files.append(f)
        for r in _read(f)['rows']:
            c = r['c']
            if c['paid']==r['anchor']:
                continue
            assert c['paid']
            pt = Q.episode(b['job'])
            w = pt['windows'][c['k']]
            e = next(e for e in pt['events'] if e['step']>=w['t'] and e['kind']=='net')
            assert e['step']<pt['credit'][c['k']]['t']
            cords.append(dict(i=i,k=c['k'],event=e))
    assert len(cords)==2
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(cords=cords,method='TT947 rejected two observed legal '
        'returns that contacted the net. Compile an isolated training '
        'scorer using the actual bounce award. Keep net contact physics '
        'and continue until the landing. Do not require subsequent '
        'flight toward the partner. Keep the same executive controls '
        'and TT947 roster. No changes to the court, TT29 source, '
        'qualification or learner. Only binary feedback is used.',
        gate='Require all 29 and all 39 labels, then train separately. '
        'No transfer or game credit from this calibration.')
    _write(PLAN,p)


@contextmanager
def context():
    with patch.multiple(Q,ROOT=ROOT,PLAN=PLAN),patch.object(L,'compiled',compiled):
        yield


def report():
    Q.report()
    f = ROOT/'summary.json'
    z = _read(f)
    z['advance'] = z['original']==29 and z['tapes']==39
    _write(f,z)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with context():
            if sys.argv[1]=='run':
                Q.run(int(sys.argv[2]))
            else:
                report()
