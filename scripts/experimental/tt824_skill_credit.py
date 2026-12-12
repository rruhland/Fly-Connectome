"""Evaluate earned skill selection on fixed, independently graded left-side opportunities."""
from pathlib import Path
from time import process_time
import sys
from . import tt823_competence as M
from .tt4_transfer_trial import _read,_write,_hash

W = M.W
ROOT = Path('artifacts/tt824_skill_credit')
PLAN = ROOT/'protocol.json'
ROLES = ('old','imitate','cold','reset','locked','positive','negative','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = W.ROOT/'summary.json'
    s = _read(src)
    files = [Path(__file__),Path(M.__file__),Path(W.__file__),src,M.PLAN,W.PLAN]
    files += [W.path(r) for r in s['rows']]+[W.source(i) for i in range(18)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical diagnostic. At TT823 halfway. TT822 paired outcomes and '
        'some whole points seen. Compare unchanged TT823 competence rule reading '
        'the exact earlier optical packet on the 27 TT822 decisions in assignment '
        'order. Both actions have already received native verification. Original '
        'movement from that TT821 state including original timing. Observe only '
        'the credit for the chosen action, no other label enters update. No '
        'opponent or body continuation on this matched stream. Earlier practice '
        'receipts only TT817 and identical nine available lessons. One-sided '
        'labels restricted in both phases. Reset has no prior and restarts each '
        'point. Locked keeps earlier practice. Recall first half before and after '
        'new updates with memory fixed. Compare movement retention separately.',
        gate='For decision learning require more legal than cold, reset, locked '
        'and both one-sided rules on all 27. For faster acquisition require more '
        'first half returns than cold. Require first half frozen result to lose '
        'no more than one legal after second half. Report always-imitate.'))


def initial(role):
    p = _read(M.PLAN)
    r = M.initial(p,'cold' if role=='reset' else role)
    if role in ('positive','negative'):
        r.lessons = [v for v in r.lessons if v[-1]==int(role=='positive')]
        r.role = 'carry'
    return r


def score(mem,role,key,pair,update):
    r = mem.choose(key)
    if role=='old':
        r['use'] = False
    success = pair[int(r['use'])]
    if update and role not in ('old','imitate','locked'):
        if role not in ('positive','negative') or success==(role=='positive'):
            mem.update(dict(route=r,clock=None),success)
    return dict(choice=r,legal=success)


def study(role,rows):
    mem = initial(role)
    trace = []
    parent = -1
    early = [r for r in rows if r['parent']<9]
    def retention():
        return sum(score(mem,role,W.np.array(r['key']),r['pair'],False)['legal'] for r in early)
    for i,r in enumerate(rows):
        if i==len(early):
            before = retention()
        if role=='reset' and r['parent']!=parent:
            mem = initial(role)
        parent = r['parent']
        trace.append(score(mem,role,W.np.array(r['key']),r['pair'],True))
    return dict(wins=sum(v['legal'] for v in trace),first=sum(v['legal'] for v in trace[:len(early)]),
                retention=[before,retention()],trace=trace)


def run():
    start = process_time()
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    rows = []
    for r in _read(W.ROOT/'summary.json')['rows']:
        z = _read(W.path(r))
        q = _read(W.source(r['parent']))['point']
        x = q['windows'][r['leg']]['ticks'][0]['x']
        assert x==z['history'][0]['x'] and W.cue(x)
        assert [q['credit'][r['leg']]['legal'],z['replay']['legal']]==r['legal'][:2]
        rows.append(dict(parent=r['parent'],leg=r['leg'],key=W.key(x).tolist(),pair=r['legal'][:2]))
    assert [(v['parent'],v['leg']) for v in rows]==sorted((v['parent'],v['leg']) for v in rows)
    results = {k:study(k,rows) for k in ROLES}
    c = results['carry']
    benefit = c['wins']>max(results[k]['wins'] for k in ROLES[2:-1])
    early = c['first']>results['cold']['first']
    retained = c['retention'][1]>=c['retention'][0]-1
    print({k:(v['wins'],v['first'],v['retention']) for k,v in results.items()},benefit,early,retained)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,rows=rows,benefit=benefit,
        acceleration=early,retained=retained,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
