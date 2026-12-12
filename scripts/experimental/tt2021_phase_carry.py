"""Does memory from repeated strikes belong after the first release?"""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2020_second_drop as C
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2021_phase_carry')
PLAN = ROOT/'protocol.json'
T,H,A = C.T,C.H,C.A
ROLES = ['motor','rotated']


def design():
    ROOT.mkdir()
    p = _read(C.PLAN)
    for f in [Path(__file__),C.PLAN,C.ROOT/'summary.json']+[
            C.ROOT/f'{key}-reset.json.gz' for _,key in C.JOBS]:
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p.update(roles=ROLES,method='TT2020 reanalysis after worse initial height with carry. '
        'Use table response for the initial release, then on first optically '
        'observed descent after reversal replace the transient update by '
        'the estimate from the previous drop. Continue optical updates. '
        'Rotated gets a different drop in cyclic order. Compare all to '
        'TT2020 reset on identical seeds. No additional fitting.',
        gate='Seek at least three ten-flight runs and more than reset and rotated, '
        'with identical first rises to reset. Historical diagnostic.')
    _write(PLAN,p)


def player(estimate):
    def make(nominal,limits,lens,role):
        actor = H.player(nominal,limits,lens,'motor')
        b = actor.bounce
        step = b.step
        def resume(x,q,ref):
            first = b.trials==0
            u = step(x,q,ref)
            if first and b.trials:
                b.e = estimate[role]
                b.updates[-1]['estimate'] = b.e
            return u
        b.step = resume
        return actor
    return make


@contextmanager
def study(i):
    e = _read(PLAN)['carry']
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,PROFILES=H.PROFILES,JOBS=[C.JOBS[i]],
                        ROLES=ROLES,player=player(dict(motor=e[i],rotated=e[i-1]))):
        yield


def report():
    src = _read(C.ROOT/'summary.json')
    rows = []
    for i,r in enumerate(src['rows']):
        with study(i):
            v, = A.report()['rows']
        name = v['profile']
        reset = _read(C.ROOT/f'{name}-reset.json.gz')
        v['reset'] = r['reset']
        for role in ROLES:
            a = _read(ROOT/f'{name}-{role}.json.gz')
            first = next(b['step'] for b in reset['trial']['events'] if b['kind']=='bounce')
            assert a['trial']['actions'][:first]==reset['trial']['actions'][:first]
            assert v[role]['rises'][:1]==r['reset']['rises'][:1]
        rows.append(v)
    stats = {k:[r[k]['count'] for r in rows] for k in [*ROLES,'reset']}
    a,b,c = [sum(n>=10 for n in v) for v in stats.values()]
    return dict(plan=_hash(PLAN),rows=rows,counts=stats,passed=a>=3 and a>max(b,c))


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    elif sys.argv[1]=='run':
        with study(int(sys.argv[2])):
            T.run(0)
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['counts'],s['passed'])
