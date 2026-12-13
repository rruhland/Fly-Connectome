"""Account for each historical arrival and reconstruct the isolated final search."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2366_native_reach as N
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2367_reach_audit')
X,S = N.X,N.S


def last():
    stats = {}
    with np.load(X.DATA) as d:
        for mode in X.MODES:
            fields = {k[len(mode)+1:]:v for k,v in d.items() if k.startswith(mode+'_')}
            seq = iter(range(0,len(fields['z']),32))
            def replay(z):
                i = next(seq)
                np.testing.assert_allclose(fields['z'][i:i+32],z,rtol=0.,atol=1.e-12)
                return {k:v[i:i+32] for k,v in fields.items()}
            restore = X.generate(replay)
            np.testing.assert_allclose(restore['loss'],fields['loss'],rtol=0.,atol=1.e-12)
            face = X.B.features(fields['approach'],fields['motion'])['face']
            stats[mode] = dict(attempts=len(face),won=int(fields['legal'].sum()),
                               face=int(face.sum()),paired=int(fields['shifts'].all(1).sum()))
        return str(d['prefix']),stats


def report():
    assert all(_hash(Path(f))==v for f,v in _read(N.PLAN)['pins'].items())
    prefix,stats = last()
    files = [Path(__file__),N.PLAN,X.PLAN,X.DATA]
    rows = []
    for i in range(3):
        f = N.ROOT/f'part-{i}.json.gz'
        files.append(f)
        d = _read(f)
        assert d['plan']==_hash(N.PLAN)
        rows.extend(d['rows'])
    rows.sort(key=lambda r:r['i'])
    unresolved,counts = [],{}
    errors = []
    with np.load(X.DATA) as d:
        limits = d['limits']
    with np.load(N.V.RESULT) as old:
        y = old['legal']
    historical = {v['prefix']:r for v,r in zip(_read(N.V.ROOT/'summary.json')['rows'],y,strict=True)}
    for r,(expected,p,w) in zip(rows,N.examples(),strict=True):
        proof = r.pop('proof')
        assert r==expected
        cert = r['cert']
        tag = cert['atlas']+' '+cert['support']
        counts[tag] = counts.get(tag,0)+1
        if proof is None:
            assert r['index'] is None and r['prefix']==prefix and not historical[prefix].any()
            assert all(v['won']==0 for v in stats.values())
            unresolved.append([r['launch'],r['leg']])
            continue
        u = S.P.T.motion(w['ticks'][0]['ref'],limits,r['pose'],r['eta'],r['z'])[0]
        np.testing.assert_array_equal(u,proof['u'])
        assert proof['award']['kind']=='legal_return' and proof['award']['side']==1
        assert proof['separation']['collider']=='learner_racket'
        delta = float(np.max(abs(np.subtract(proof['separation']['velocity'],r['exit']))))
        assert delta==proof['error']<1.e-7
        assert r['onset']<proof['separation']['step']<=proof['award']['step']==r['onset']+proof['steps']
        errors.append(delta)
    return dict(pins=S.W.T.G.B.A.pins(files),n=len(rows),awards=len(errors),error=max(errors),
                paired=sum(bool(r.get('paired')) for r in rows),own=sum(bool(r.get('own')) for r in rows),
                unresolved=unresolved,certificates=counts,attempts=stats)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)
