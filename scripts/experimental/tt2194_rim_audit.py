"""Check public activation, exact strokes, received changes and first live differences."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2193_live_rim as T, tt2101_vertical_audit as V
from .tt4_transfer_trial import _read,_hash,_write

F,L,A,J = T.F,T.L,V.A,V.J
ROOT = Path('artifacts/tt2194_rim_audit')


def collect(mode):
    folder = T.ROOT/mode
    plan = folder/'protocol.json'
    p = _read(plan)
    assert p['deck']==_read(T.ROOT/'prior/protocol.json')['deck']
    with T.study(),F.study(),L.study(),L.G.study(mode):
        games,s = L.G.W.collect('fixed')
    paths = sorted(folder.glob('fixed-??.json.gz'))
    assert len(games)==len(paths)==12
    assert _read(folder/'fixed.json')['protocol']==_hash(plan)
    with np.load(T.BANK) as f,np.load(T.C.K.G.LIMITS) as lim:
        bank,limits = dict(f),lim['limits']
    arm = A.A.J.rotary.Arm()
    rows = []
    for i,g in enumerate(games):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['start']==(p['start'] if not i else games[i-1]['end'])
        assert not g['end']['credit_updates']
        assert g['returns']==sum(c['legal'] for pt in g['points'] for c in pt['credit'])
        for j,pt in enumerate(g['points']):
            if not pt['credit']:
                assert pt['reason']=='no_playable_feed'
                continue
            assert 'program' not in (pt['credit'][0]['eligibility'] or {})
            with patch.object(J.P.partner,'request',T.partner.request):
                receipts = list(J.receipts(pt))
            for r in receipts:
                k = r['leg']
                w,c = pt['windows'][k],pt['credit'][k]
                e = c['eligibility']
                t = w['ticks'][0]
                alert = (r['public_depth'] or 0.)>=1.1
                a = {'prior':0,'initial':2,'direct':1}[mode] if alert else 0
                assert c['legal']==r['paid'] and e['program']==a
                np.testing.assert_array_equal(e['estimate'],L.W.M.key(t,p['fixed']))
                if a:
                    u = T.gesture(t,limits,bank,a)
                    n = min(len(u),len(w['ticks']))
                    np.testing.assert_allclose(np.array(pt['actions'][w['t']:w['t']+n])[:,:5],
                                               u[:n],rtol=0,atol=1.e-12)
                req = pt['placements']['requested'][k]
                r.update(i=i,j=j,action=a,alert=alert,fallback=req['selected_index'],
                         **A.A.describe(arm,pt,k))
                rows.append(r)
    assert len(rows)==s['answered']
    s['bounce'] = A.A.G.stats(rows)
    s['by_type'] = {name:A.A.grade([r for r in rows if fn(r)]) for name,fn in [
        ('alert',lambda r:r['alert']),('deep',lambda r:r['v']['depth']>=1.1),
        ('wide',lambda r:r['wide']),('low',lambda r:r['optical_height']<1.),
        ('repeated',lambda r:r['multiple'] and r['previous_multiple']),
        ('fallback',lambda r:(r['fallback'] or 0)>0),('unknown',lambda r:r['fallback'] is None)]}
    return games,dict(s,rows=rows),paths+[plan,folder/'fixed.json',folder/'replay/fixed.json']


def report():
    paths = [Path(m.__file__) for m in (T,F,L,V,J,A,A.A,A.J,A.A.G)]+[Path(__file__),T.BANK]
    games,s = {},{}
    for mode in T.MODES:
        games[mode],s[mode],files = collect(mode)
        paths.extend(files)
    diff = {k:A.J.differences(games['direct'],games[k]) for k in T.MODES[1:]}
    d = s['direct']['stats']
    passed = s['direct']['rate']>=.99
    for k,v in diff.items():
        passed &= sum(r['net'] for r in v)>=(3 if k=='prior' else 2) and all(r['net']>=0 for r in v)
        passed &= d['total']>s[k]['stats']['total'] and d['median']>=s[k]['stats']['median']
    return dict(pins=T.W.T.G.B.A.pins(paths),summary=s,changes=diff,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for mode,d in s['summary'].items():
        print(mode,d['stats'],d['by_type'],d['rate'])
    print(s['changes'],s['passed'])
