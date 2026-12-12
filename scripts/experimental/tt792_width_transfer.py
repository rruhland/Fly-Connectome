"""Transfer the wide response and its depth extension to a third development panel."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt788_audit as A, tt786_fresh_clock as F, tt789_extended_reach as E
from .tt4_transfer_trial import _read,_hash,_write

M,C,G,X,P,T = A.M,A.C,A.G,A.X,A.P,A.T
ROOT = Path('artifacts/tt792_width_transfer')
PLAN = ROOT/'protocol.json'
NAMES = ('combined','depth')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(M.ROOT/'summary.json')['promote']
    assert _read(E.ROOT/'summary.json')['stats']['brake']['advance']
    files = [Path(m.__file__) for m in (M,A,F,E,E.L,E.W,X,C,G,P,T)]
    files.extend([Path(__file__),M.PLAN,E.PLAN,F.PLAN])
    files.extend(m.ROOT/'summary.json' for m in (M,E,F))
    files.extend(F.path('carry',i) for i in range(24))
    p = _read(F.PLAN)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        decks={k:p['deck'] for k in NAMES},starts={k:p['start'] for k in NAMES},
        method='TT786 now historical. Published aggregate results and individual scores seen. '
        'Same opening memory and full 24 assignments, independent causal updates within '
        'each arm. Compare unchanged TT788 and an extended range brake supported by TT789 '
        'on TT775 and TT783. Apply at any count. Preserve original TT758 priority. No '
        'additional reach branch. Reuse TT786 only with exact movement command equality '
        'and reconstructed timing updates. Start all disagreements live from the serve. '
        'No tuning, new roster or present qualification claim.',
        gate='Seek better lateral median and total vs TT786, compact median no lower, '
        'at most one immediate, >=99% replies, positive net first-changed awards. For '
        'extension require higher median and total than combined and no extra zero.'))


class Depth(M.Motor):
    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        if isinstance(memory,C.Memory) and 'wide' not in e:
            k,path = E.L.context(self,x,q,prev,ref,d)
            if k['r']<.07 and k['depth']>3.3:
                d = d+E.L.repair(self,k,path,2)
                e = dict(e,wide='brake')
        return d,e


def context():
    return patch.multiple(M,PLAN=PLAN,ROOT=ROOT,ROSTERS=NAMES,baseline=lambda name,i:F.path('carry',i))


def report():
    p = T.check()
    results = {name:A.audit(p,name,model()) for name,model in zip(NAMES,(M.Motor,Depth))}
    def better(z):
        a,b = z['lateral'],z['baseline']['lateral']
        return (C.R.beats(a,b) and z['compact']['median']>=z['baseline']['compact']['median']
                and z['all']['zeros']<=1 and z['counts']['answers']>=.99*z['all']['total'] and z['net']>0)
    a,b = results.values()
    extend = better(b) and C.R.beats(b['all'],a['all']) and b['all']['zeros']<=a['all']['zeros']
    print(better(a),better(b),extend)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,combined=better(a),
                                       depth=better(b),extend=extend))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with P.M.context(),P.C.context(),context(),M.context(),X.context(),patch.object(G,'Movement',C.Motion):
            if cmd=='report':
                report()
            else:
                with patch.object(M,'Motor',M.Motor if cmd=='combined' else Depth):
                    M.run(cmd,NAMES.index(cmd)+2)
