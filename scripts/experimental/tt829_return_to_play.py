"""Retest the earlier TT811 course after left practice and revisit matched left probes."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from statistics import median
import sys
import numpy as np
from . import tt827_lifetime_play as U, tt824_skill_credit as A
from .tt4_transfer_trial import _read,_write,_hash

M,W,J = U.M,U.W,U.M.J
ROOT = Path('artifacts/tt829_return_to_play')
PLAN = ROOT/'protocol.json'
LAST = U.ROOT/'carry-17.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (J,U,W,M,A,J.F.X)]
    files += [Path(__file__),J.PLAN,U.PLAN,A.ROOT/'summary.json',J.ROOT/'summary.json']
    files += [J.ROOT/f'carry-{i:02}.json.gz' for i in range(24)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        design='TT827 carry after extended left practice, including entire timing '
        'and live competence memories. Revisit all original TT811 starts against '
        'TT478 with continuous updates. TT811 was played earlier and its timing '
        'updates are in the history. Retention only. Use the old physical tape '
        'only after exact drive and activation checks on all public windows. A '
        'different command, slow or wing activation requires a whole native rerun. '
        'Also test the final selectors on the TT824 paired fixed left probes '
        'before and after, with no updates and original timing for old actions. '
        'Historical TT825 retention checks and part of TT827 seen.',
        gate='Preserve TT811 median and at least 95% of its total, no additional '
        'opening faults, >=99% replies, and lose at most one of 27 matched left '
        'returns after repeating the old course. Report live and reused starts.'))


def probe(mem):
    rows = _read(A.ROOT/'summary.json')['rows']
    use = [mem.choose(np.array(r['key']))['use'] for r in rows]
    return dict(legal=sum(r['pair'][int(b)] for r,b in zip(rows,use,strict=True)),use=use)


def reuse(g,m,mem):
    check = J.verify(g,m,mem)
    if check is None:
        return
    # Check routing too, even in case different movements had identical commands.
    v = U.Memory('carry',mem.state())
    for p in g['points']:
        for w,c in zip(p['windows'],p['credit'],strict=True):
            x = w['ticks'][0]['x']
            if W.cue(x):
                r = v.choose(W.key(x))
                if r['use']:
                    return
                v.lessons.append([r['key'],0,int(c['legal'])])
    assert v.lessons==check[0].lessons
    return check


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    src = _read(U.ROOT/'summary.json')
    assert src['results']['carry']['files'][-1]==_hash(LAST)
    mem = U.Memory('carry',_read(LAST)['end'])
    before = probe(mem)
    m = J.D.Motor()
    m.wing = W.Wing(m)
    deck = _read(J.PLAN)['deck']
    J.S.C.worker([0])
    J.S.M.WORLD[0][0].max_steps = 1000000
    scores,answers,files = [],[],[]
    live = []
    cpu = 0.
    with (M.context(),patch.object(J.C,'Memory',U.Memory),patch.object(J.S.M.C.core,'draw',W.A.DRAW)):
        for i in range(24):
            start = mem.state()
            f = ROOT/f'game-{i:02}.json.gz'
            old = _read(J.ROOT/f'carry-{i:02}.json.gz')
            if f.exists():
                z = _read(f)
                assert z['start']==start and z['protocol']==_hash(PLAN) and z['initial']==_hash(LAST)
                g = z['physical'] or old
                mem,trace = (J.verify(g,m,mem,True) if z['physical'] else reuse(g,m,mem))
                assert z['trace']==trace and z['end']==mem.state()
            else:
                now = process_time()
                check = reuse(old,m,mem)
                if check is None:
                    g = J.F.X.native(i,deck,m,mem)
                    copy,trace = J.verify(g,m,U.Memory('carry',start),True)
                    assert copy.state()==mem.state()
                else:
                    g = old
                    mem,trace = check
                z = dict(start=start,end=mem.state(),protocol=_hash(PLAN),initial=_hash(LAST),
                    physical=g if check is None else None,index=i,trace=trace,cpu=process_time()-now)
                _write(f,z)
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert J.S.match.verify_stream(g,deck,i)==g['returns']
            if z['physical']:
                live.append(i)
            scores.append(g['returns'])
            answers.append(sum(o['powered'] for pt in g['points'] for o in M.P.rally_outcomes(pt['events'])))
            files.append(_hash(f))
            cpu += z['cpu']
            print(i,scores[-1],bool(z['physical']),len(mem.lessons),flush=True)
    after = probe(mem)
    prev = _read(J.ROOT/'summary.json')['results']['carry']
    ok = (median(scores)>=prev['median'] and sum(scores)>=.95*prev['total'] and
          all(a or not b for a,b in zip(scores,prev['scores'],strict=True)) and
          sum(answers)>=.99*sum(scores) and after['legal']>=before['legal']-1)
    print(median(scores),sum(scores),sum(answers),live,before['legal'],after['legal'],ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),initial=_hash(LAST),before=before,
        after=after,live=live,scores=scores,answers=answers,files=files,cpu=cpu,retained=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
