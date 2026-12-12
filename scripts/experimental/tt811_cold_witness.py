"""Independently verify the cold comparator's opening streak. Exclude it from qualification."""
from pathlib import Path
from unittest.mock import patch

from . import tt811_fresh_intercept as J, tt783_witness as V
from .tt4_transfer_trial import _read,_write,_hash


def run():
    p = J.T.check()
    f,g = J.F.resolve('cold',0)
    assert f==J.F.path('cold',0) and not g['donor'] and g['returns']>=100
    mem = J.memory('cold',p)
    assert g['start']==mem.state() and mem.n==[0,0]
    copy,trace = J.verify(g,J.D.Motor(),mem,True)
    assert copy.state()==g['end'] and trace==g['trace']
    succ = J.F.path('cold',1)
    assert _read(succ)['start']==g['end']
    assert J.S.match.verify_stream(g,p['deck'],0)==g['returns']
    with patch.object(V.X,'ROOT',J.ROOT/'cold-witness'):
        V.X.ROOT.mkdir(exist_ok=True)
        out = V.witness(dict(index=0,returns=g['returns'],origin=str(f),source=_hash(f)))
    r = _read(out)
    assert r['source']==_hash(f) and r['returns']==g['returns']
    assert all(_hash(Path(k))==v for k,v in r['pins'].items())
    assert all(a['clearance']['clear'] and not a['clearance']['penetration_samples'] for a in r['points'])
    files = [Path(__file__),J.PLAN,Path(J.__file__),out,f,succ]
    result = {k:r[k] for k in ('index','returns','controls','samples','replies','cpu')}
    result.update(role='cold',primary=False,assigned=p['deck']['assessment'][0]['id'],
                  start=g['start']['n'],end=g['end']['n'],points=[a['stats']['near'] for a in r['points']],
                  nearest=min(a['clearance']['nearest']['signed_m'] for a in r['points']),
                  terminal=min(a['clearance']['terminal_state']['signed_m'] for a in r['points']))
    print(result,flush=True)
    _write(out.parent/'verified.json',dict(result,pins={str(a.resolve().relative_to(Path.cwd())):_hash(a) for a in files}))


if __name__=='__main__':
    with J.context():
        run()
