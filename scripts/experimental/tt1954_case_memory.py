"""Check if a previously observed win or loss actually changed the chosen stroke."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1953_lesson_audit as A
from .tt4_transfer_trial import _hash,_read,_write

L,W = A.L,A.L.W
ROOT = Path('artifacts/tt1954_case_memory')


def trace(model,q,label,records):
    chosen,_ = model.choose(q,records)
    base,_ = model.choose(q,[])
    if chosen==base:
        return None
    outcome = None if label is None else [bool(label[j]) for j in (chosen,base)]
    pivot = []
    for i in range(len(records)):
        j,_ = model.choose(q,records[:i]+records[i+1:])
        if j!=chosen:
            pivot.append(dict(index=i,prior_action=records[i][1],prior_win=records[i][2],
                without=j,would_pay=None if label is None else bool(label[j])))
    return dict(chosen=chosen,frozen=base,paid=outcome,pivot=pivot)


def historical():
    rows,d = W.load()
    q,y = d['onset'][W.N:],d['legal'][W.N:,0]
    tested = _read(L.S.ROOT/'summary.json')['results']['onset']['modes']
    m = A.Check()
    changed,records = [],[]
    for j,(v,label) in enumerate(zip(q,y,strict=True)):
        a,score = m.choose(v)
        assert a==tested['online']['actions'][j]
        assert m.choose(v,[])[0]==tested['frozen']['actions'][j]
        case = trace(m,v,label,m.records)
        if case:
            changed.append(dict(index=j,**case))
        paid = bool(label[a])
        m.records.append((v,a,paid))
        r = rows[W.N+j]
        records.append(dict(index=j,launch=r['launch'],leg=r['leg'],action=a,paid=paid))
    return dict(changed=changed,records=records)


def live():
    m = A.Check()
    changes,records = [],[]
    for f in sorted((L.ROOT/'online').glob('fixed-??.json.gz')):
        g = _read(f)
        for pt in g['points']:
            for k,c in enumerate(pt['credit']):
                e = c['eligibility'] or {}
                if 'estimate' not in e:
                    continue
                q = np.array(e['estimate'])
                j = len(records)
                a,_ = m.choose(q)
                assert a==e['program']
                case = trace(m,q,None,m.records)
                if case:
                    changes.append(dict(index=j,**case))
                records.append(dict(index=j,launch=pt['card']['id'],leg=k,action=a,paid=c['legal']))
                m.records.append((q,a,c['legal']))
    assert len(records)==_read(A.ROOT/'summary.json')['summary']['online']['answered']
    return dict(changed=changes,records=records)


def report():
    paths = [Path(__file__),Path(A.__file__),L.BANK,L.S.ROOT/'summary.json',A.ROOT/'summary.json']
    paths.extend(sorted((L.ROOT/'online').glob('fixed-??.json.gz')))
    return dict(pins=W.T.G.B.A.pins(paths),historical=historical(),live=live())


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['historical']['changed'],s['live']['changed'])
