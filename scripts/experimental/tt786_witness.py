"""Reissue a completed primary TT786 game through the independent native verifier."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt786_fresh_clock as M, tt783_witness as V
from .tt4_transfer_trial import _read,_hash,_write


def check(i):
    p = M.T.check()
    previous = p['start']
    files = [Path(__file__),M.PLAN,M.WARM]
    for k in range(i+1):
        f,g = M.resolve('carry',k)
        files.append(f)
        assert g['start']==previous and g['returns']==M.S.match.verify_stream(g,p['deck'],k)
        previous = g['end']
    assert g['returns']>=100
    m = M.G.L.D.Field()
    mem,trace = M.C.verify(g,m,M.memory('carry',p,g['start']),True)
    assert mem.state()==g['end'] and trace==g['trace']
    with patch.object(V.X,'ROOT',M.ROOT):
        out = V.witness(dict(index=i,returns=g['returns'],origin=str(f),source=_hash(f)))
    r = _read(out)
    assert r['source']==_hash(f) and r['returns']==g['returns']
    assert all(_hash(Path(k))==v for k,v in r['pins'].items())
    assert all(v['clearance']['clear'] and not v['clearance']['penetration_samples'] for v in r['points'])
    files.append(out)
    result = {k:r[k] for k in ('index','returns','controls','samples','replies','cpu')}
    result.update(assigned=p['deck']['assessment'][i]['id'],start=g['start']['n'],end=g['end']['n'],
        points=[a['stats']['near'] for a in r['points']],witness=out.name,
        nearest=min(a['clearance']['nearest']['signed_m'] for a in r['points']),
        terminal=min(a['clearance']['terminal_state']['signed_m'] for a in r['points']))
    print(result,flush=True)
    _write(M.ROOT/f'verified-{i:02}.json',dict(result,pins={str(a.resolve().relative_to(Path.cwd())):_hash(a) for a in files}))


if __name__=='__main__':
    with M.context():
        check(int(sys.argv[1]))
