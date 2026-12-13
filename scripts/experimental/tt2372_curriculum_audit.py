"""Check public decisions and distinguish memory recall from preservation of skills."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2371_curriculum_exam as E
from .tt4_transfer_trial import _hash,_read,_write

C,S = E.C,E.S
ROOT = Path('artifacts/tt2372_curriculum_audit')


def report():
    assert all(_hash(Path(f))==h for f,h in _read(E.PLAN)['pins'].items())
    d,mem,summary = E.players()
    assert _read(E.ROOT/'practice.json')==summary
    with np.load(E.DATA) as f:
        exam = dict(f)
    np.testing.assert_array_equal(exam['i'],np.r_[d['test'],np.arange(99),158+d['anchor']])
    with np.load(S.P.ROOT/'carry.npz') as f:
        ix = exam['i']
        x = f['x'][ix]
        prior = S.L.infer(f['x'],S.P.F.Q.S.models()[0])[ix]
        np.testing.assert_array_equal(exam['prefix'],f['prefix'][ix])
        np.testing.assert_array_equal(exam['g'],f['groups'][ix])
        np.testing.assert_array_equal(exam['paid'][:,-1],f['result'][ix,0,0])
    for j,mode in enumerate(C.MODES):
        decisions = [mem[mode].choose(key,z) for key,z in zip(x,prior,strict=True)]
        np.testing.assert_array_equal([v[0] for v in decisions],exam['z'][:,j])
        np.testing.assert_array_equal([v[1] for v in decisions],exam['source'][:,j])
        for g,group in enumerate(('earlier','later','anchors')):
            mask = exam['g']==g
            y = exam['paid'][mask]
            score = dict(n=len(y),won=int(y[:,j].sum()),saved=int((y[:,j]&~y[:,-1]).sum()),
                         lost=int((~y[:,j]&y[:,-1]).sum()))
            if g:
                score['paired'] = int(exam['paired'][mask,j].sum())
            if g==2 and mode not in ('cold','local'):
                np.testing.assert_array_equal(exam['paired'][mask,j],[r['paired'] for r in C.verified()])
                np.testing.assert_array_equal(exam['z'][mask,j],d['z'])
                assert score['won']==score['n']==13
            summary[mode][group] = score
    a = summary['carry']
    benefit = {}
    for k in ['shuffle','wins','cold']:
        m = summary[k]
        benefit[k] = (a['all']['first']>=m['all']['first']+(3 if k=='shuffle' else 1)
                      and a['all']['six']>=m['all']['six'] and
                      (k=='shuffle' or a['later']['won']>=m['later']['won']))
    advance = all(a['later']['won']>=summary[k]['later']['won']+2 and
                  a['later']['paired']>=summary[k]['later']['paired'] for k in ('local','frozen'))
    files = [Path(__file__),E.PLAN,E.DATA,E.ROOT/'practice.json']
    return dict(pins=S.W.T.G.B.A.pins(files),summary=summary,benefit=benefit,advance=advance,
                later_launches=len(set(d['held_launches'].tolist())))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['advance'],s['benefit'],s['later_launches'])
