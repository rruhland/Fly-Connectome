"""Opening protection by earlier optical learning, with full live consequences."""
from pathlib import Path
from time import process_time
from statistics import median
from unittest.mock import patch
import sys
from . import tt861_dual_retention as R, tt868_opening_clearance as V
from .tt4_transfer_trial import _read,_write,_hash

X,M,W,J,U,H = R.X,R.M,R.W,R.J,R.U,V.H
ROOT = Path('artifacts/tt870_opening_protection')
PLAN = ROOT/'protocol.json'
LAST = R.LAST


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(V.ROOT/'summary.json')['advance']
    files = [Path(v.__file__) for v in (R,R.R,U,M,J,X.M,J.F.X,V,H,H.N,H.H)]
    files += [Path(__file__),LAST,V.PLAN,V.ROOT/'summary.json',H.ROOT/'summary.json',
              R.ROOT/'summary.json',R.PLAN,U.PLAN,X.PLAN,X.ROOT/'summary.json']
    files += [X.path(n,i,'trio') for n in range(2) for i in range(12)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        design='Same TT859 practice endpoint and TT861 24 historical consecutive '
        'starts. TT836 final height fit held fixed, with both competence and '
        'timing memory carried and updating. Only on the first delivered shot '
        'of a streak before any award, use TT835 on learned net warning at '
        '+10 for ordinary movement. No further activation after a partner '
        'miss and new serve. No native input or deployed planner. Require '
        'exact TT829 command, slow and routing checks before reusing TT850 '
        'games. Regenerate on change. TT868 matched opening effects known. '
        'This is one historical control comparison against TT861.',
        gate='Require <=1 immediate with no new opening loss, >=99% replies, '
        'median and count reaching 30 no lower than TT861, and at least one '
        'recovered opening reaching ten. Report total and both panels. '
        'No fresh qualification from this known course.'))


class Memory(U.Memory):
    # A new instance is constructed at each fresh streak, never on a serve.
    def __init__(self,role,state):
        super().__init__(role,state)
        self.opening = True

    def update(self,e,legal):
        super().update(e,legal)
        self.opening = False


class Motor(X.M.Motor):
    def __init__(self):
        super().__init__()
        self.wing = W.Wing(self)
        self.fit = H.Memory('observe',_read(H.ROOT/'summary.json')['ends'][-1])

    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        if isinstance(memory,Memory) and memory.opening:
            r = H.estimate(self,self.fit,x,q,prev,ref,d)
            if r['expected']<H.H.CUT and r['radius']<.07:
                u,_ = H.N.response(self,x,q,prev,ref,d)
                d = d+u
                e = dict(e,lift=r['expected'])
        return d,e


def path(index):
    return ROOT/f'game-{index:02}.json.gz'


def source(index):
    return X.path(index//12,index%12,'trio')


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    state = _read(LAST)['end']
    m = Motor()
    decks = _read(X.PLAN)['decks']
    J.S.C.worker([4])
    J.S.M.WORLD[0][0].max_steps = 1000000
    scores,answers,files,live,lifts = [],[],[],[],[]
    cpu = 0.
    with (patch.object(M,'Memory',Memory),M.context(),patch.object(J.S.M.C.core,'draw',W.A.DRAW)):
        for index in range(24):
            n,i = divmod(index,12)
            deck = decks[n]
            mem = Memory('carry',state)
            f = path(index)
            old = _read(source(index))
            if f.exists():
                z = _read(f)
                assert z['start']==state and z['protocol']==_hash(PLAN)
                g = z['physical'] or old
                mem,trace = (J.verify(g,m,mem,True) if z['physical'] else R.R.reuse(g,m,mem))
                assert z['trace']==trace and z['end']==mem.state()
            else:
                now = process_time()
                check = R.R.reuse(old,m,mem)
                if check is None:
                    g = J.F.X.native(i,deck,m,mem)
                    copy,trace = J.verify(g,m,Memory('carry',state),True)
                    assert copy.state()==mem.state()
                else:
                    g = old
                    mem,trace = check
                z = dict(start=state,end=mem.state(),protocol=_hash(PLAN),index=index,
                    physical=g if check is None else None,trace=trace,cpu=process_time()-now)
                _write(f,z)
            assert not mem.opening
            state = mem.state()
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert J.S.match.verify_stream(g,deck,i)==g['returns']
            if z['physical']:
                live.append(index)
            for k,c in enumerate(c for pt in g['points'] for c in pt['credit']):
                if 'lift' in (c['eligibility'] or {}):
                    assert not k and z['physical']
                    lifts.append(index)
            scores.append(g['returns'])
            answers.append(sum(o['powered'] for pt in g['points'] for o in M.P.rally_outcomes(pt['events'])))
            files.append(_hash(f))
            cpu += z['cpu']
            print(index,scores[-1],bool(z['physical']),index in lifts,len(mem.lessons),flush=True)
    prev = _read(R.ROOT/'summary.json')['scores']
    a,b = map(X.M.stats,(scores,prev))
    ok = (a['median']>=b['median'] and a['reached']>=b['reached'] and a['zeros']<=1 and
          all(x or not y for x,y in zip(scores,prev,strict=True)) and sum(answers)>=.99*sum(scores)
          and any(x>=10 and not y for x,y in zip(scores,prev,strict=True)))
    print(a,sum(answers),live,lifts,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),initial=_hash(LAST),stats=a,lifts=lifts,
        panels=[X.M.stats(scores[:12]),X.M.stats(scores[12:])],live=live,scores=scores,
        answers=answers,files=files,cpu=cpu,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
