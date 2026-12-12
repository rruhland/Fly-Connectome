"""Revisit both TT850 decks with the same learner after TT859 practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from statistics import median
import sys
import numpy as np
from . import tt859_renewed_competence as U, tt829_return_to_play as R
from .tt4_transfer_trial import _read,_write,_hash

X,M,W,J = U.X,U.M,U.W,U.M.J
ROOT = Path('artifacts/tt861_dual_retention')
PLAN = ROOT/'protocol.json'
LAST = U.ROOT/'carry-17.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (J,U,X,X.M,W,M,R,J.F.X)]
    files += [Path(__file__),X.PLAN,U.PLAN,R.A.ROOT/'summary.json',X.ROOT/'summary.json',
              U.ROOT/'summary.json',LAST]
    files += [X.path(n,i,'trio') for n in range(2) for i in range(12)]
    assert _read(U.ROOT/'summary.json')['results']['carry']['files'][-1]==_hash(LAST)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        design='Historical TT850 revisit with TT859 timing and competence after '
        '18 left points. All TT850 outcomes already in the initial competence '
        'data. Carry timing and competence through all 24 starts in TT614 '
        'then TT708 order. Check every direct command and slow activation, '
        'plus separate check of all wing choices, before accepting any cached '
        'play. On a difference, replay whole game live. Before and after, '
        'report TT824 paired probe under original TT806 timing and motion '
        'to isolate effects on routing. Also record frozen choices on 68 '
        'actual TT859 left experiences. Two changes in the earlier 57 TT848 '
        'and TT850 left choices seen on initial inspection. No fresh credit.',
        gate='Preserve median and at least 95% total, no new opening loss, '
        '>=99% answers. TT824 fixed probe loses <=1, report any changes '
        'on TT859 practice. Include timing and live CPU cost.'))


def probe(mem):
    data = _read(LAST)['end']['lessons'][len(_read(U.PLAN)['lessons']):]
    return dict(fixed=R.probe(mem),practice=[mem.choose(np.array(k))['use'] for k,_,_ in data])


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    mem = U.Memory('carry',_read(LAST)['end'])
    before = probe(mem)
    m = X.M.Motor()
    m.wing = W.Wing(m)
    decks = _read(X.PLAN)['decks']
    J.S.C.worker([1])
    J.S.M.WORLD[0][0].max_steps = 1000000
    scores,answers,files,live = [],[],[],[]
    cpu = 0.
    with (patch.object(M,'Memory',U.Memory),M.context(),patch.object(J.S.M.C.core,'draw',W.A.DRAW)):
        for index in range(24):
            n,i = divmod(index,12)
            deck = decks[n]
            start = mem.state()
            f = ROOT/f'game-{index:02}.json.gz'
            old = _read(X.path(n,i,'trio'))
            if f.exists():
                z = _read(f)
                assert z['start']==start and z['protocol']==_hash(PLAN)
                g = z['physical'] or old
                mem,trace = (J.verify(g,m,mem,True) if z['physical'] else R.reuse(g,m,mem))
                assert z['trace']==trace and z['end']==mem.state()
            else:
                now = process_time()
                check = R.reuse(old,m,mem)
                if check is None:
                    g = J.F.X.native(i,deck,m,mem)
                    copy,trace = J.verify(g,m,U.Memory('carry',start),True)
                    assert copy.state()==mem.state()
                else:
                    g = old
                    mem,trace = check
                z = dict(start=start,end=mem.state(),protocol=_hash(PLAN),
                    physical=g if check is None else None,index=index,trace=trace,cpu=process_time()-now)
                _write(f,z)
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert J.S.match.verify_stream(g,deck,i)==g['returns']
            if z['physical']:
                live.append(index)
            scores.append(g['returns'])
            answers.append(sum(o['powered'] for pt in g['points'] for o in M.P.rally_outcomes(pt['events'])))
            files.append(_hash(f))
            cpu += z['cpu']
            print(index,scores[-1],bool(z['physical']),len(mem.lessons),flush=True)
    after = probe(mem)
    prev = _read(X.ROOT/'summary.json')['results']['trio']
    changes = sum(a!=b for a,b in zip(before['practice'],after['practice'],strict=True))
    ok = (median(scores)>=prev['median'] and sum(scores)>=.95*prev['total'] and
          all(a or not b for a,b in zip(scores,prev['scores'],strict=True)) and
          sum(answers)>=.99*sum(scores) and after['fixed']['legal']>=before['fixed']['legal']-1)
    print(median(scores),sum(scores),sum(answers),live,changes,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),initial=_hash(LAST),before=before,
        after=after,live=live,scores=scores,answers=answers,files=files,cpu=cpu,retained=ok,changes=changes))


if __name__=='__main__':
    globals()[sys.argv[1]]()
