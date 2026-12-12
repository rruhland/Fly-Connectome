"""Audit issued pulse and drive commands, updates, native outcomes, then reissue the best carry."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from . import tt731_opening_course as C, tt613_witness as W, tt708_geometry as G
from .tt4_transfer_trial import _read,_write,_hash

M,T = C.M,C.T
audit = M.P.audit


def verify(z,model):
    mem = C.Memory(z['role'],z['start'])
    frozen = C.Memory('frozen')
    totals = Counter()
    for pt in z['points']:
        windows = {w['t']:w for w in pt['windows']}
        for leg,c in enumerate(pt['credit']):
            e = c['eligibility'] or {}
            w = windows.get(c['onset'],{})
            if 'preparation' in w:
                assert not leg and mem.role!='drive'
                a = w['preparation']
                args = [np.array(a[k]) for k in ('x','q','ref')]
                pulse = mem.pulse(*args)
                assert e['pulse']==pulse
                assert len(a['ticks'])==10-a['j'] and a['j'] in (5,6)
                totals['different'] += int(pulse!=frozen.pulse(*args))
                totals['won' if c['legal'] else 'lost'] += 1
                delta = pulse['z']@C.B.T.U.probes()[2:4,5,:]
                for j,u in enumerate(a['ticks'],a['j']):
                    expected = np.r_[np.clip(u[:5]+delta,-.8,.8),u[5]]
                    assert pt['actions'][w['t']+j]==expected.tolist()
                    totals['pulse_ticks'] += 1
            else:
                assert 'pulse' not in e
            if 'action' in e:
                assert e['action']==1
                _,d = model.read(*(np.array(w[k]) for k in ('x','q','prev','ref')))
                assert d.tolist()==w['drive'] and w['ticks']
                totals['drives'] += 1
                for j,v in enumerate(w['ticks']):
                    assert w['t']+10+j==v['t']<=c['t']
                    u = (np.r_[np.clip(d[j]-model.actor.gain@v['s'],-.8,.8),0.] if j<10 else np.zeros(6))
                    assert pt['actions'][v['t']]==u.tolist()
                    totals['drive_ticks'] += 1
            mem.update(e,c['legal'])
    assert z['end']==mem.state()
    return totals


def gate(results):
    a,b,d = (results[k] for k in ('carry','frozen','drive'))
    def beats(x,y):
        return x['median']>y['median'] and x['total']>y['total']
    return dict(carry=all(beats(a,v) for k,v in results.items() if k!='carry')
                and a['zeros']<=2 and a['zeros']<d['zeros'],
                frozen=beats(b,d) and b['zeros']<d['zeros'])


def report():
    p = T.check()
    results = {}
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for role in ('stock',*C.ROLES):
        z = audit.study(role,p)
        if role!='stock':
            games = [_read(T.path(role,i)) for i in range(24)]
            z['pulses'] = sum((verify(g,model) for g in games),Counter())
            z['geometry'] = G.study(games)
        results[role] = z
        print(role,{k:z.get(k) for k in ('scores','median','total','best','zeros','answers','pulses','cpu')})
    pairs = {k:audit.compare(results['carry'],v) for k,v in results.items() if k!='carry'}
    assert all(v['matched_first']==24 for v in pairs.values())
    print(pairs,gate(results))
    _write(C.ROOT/'summary.json',dict(protocol=_hash(C.PLAN),audit=_hash(Path(__file__)),
           results=results,pairs=pairs,advance=gate(results)))


if __name__=='__main__':
    with M.context(),C.context():
        if sys.argv[1]=='report':
            report()
        else:
            assert sys.argv[1]=='witness'
            W.verify(int(np.argmax(_read(C.ROOT/'summary.json')['results']['carry']['scores'])))
