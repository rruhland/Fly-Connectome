"""Which of the failures limiting the carried median are recoverable from the first cue?"""
from pathlib import Path
from unittest.mock import patch
import sys

from . import tt775_online_clock as L, tt765_slow_teacher as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt778_short_teacher')
PLAN = ROOT/'protocol.json'


def material():
    rows = []
    deck = _read(L.PLAN)['deck']
    for i in range(24):
        f,z = L.resolve('carry',i)
        if z['returns']>=30:
            continue
        j = len(z['points'])-1
        pt = z['points'][j]
        k = len(pt['windows'])-1
        assert pt['reason']=='arm_fault' and not pt['credit'][k]['legal']
        w = pt['windows'][k]
        x = w['ticks'][10]['x']
        c = dict(origin=str(f),point=j,leg=k,paid=False,parent=i,score=z['returns'],
                 exposure=deck['assessment'][i]['exposure'],slow=bool(pt['credit'][k]['eligibility'].get('slow')),
                 remaining=float(L.G.L.D.remaining(x)),
                 arrival=T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
        rows.append(dict(onset=w['t'],case=c,history=w['pre']+w['ticks'][:11],
                         first=k==0 and pt['opening_count']==0,prefix=digest_json(pt['actions'][:w['t']+10])))
    assert len(rows)==16
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = material()
    tasks = [dict(i=i,case=r['case'],t=r['onset'],cost=r['onset']+450) for i,r in enumerate(rows)]
    files = [Path(__file__),Path(T.__file__),Path(L.__file__),T.C.mentor.PLAN,T.C.mentor.BANK,
             Path(T.C.mentor.__file__),Path(T.O.__file__),L.PLAN,L.ROOT/'summary.json',
             *[L.path('carry',i) for i in range(24)],*[Path(r['case']['origin']) for r in rows]]
    _write(PLAN,dict(jobs=T.R.assign(tasks),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All terminal approaches from TT775 carry games scoring below 30. Switch at '
        'the first camera cue to the ordinary frozen TT476 teacher through up to 34 controls '
        'per TT765. Public observations and body only. Preserve original signed prefix '
        'through the previous command and incoming identity. Native award, restore and '
        'independently reissue every suffix. Diagnostic ceiling on historical errors only. '
        'Selection uses terminal outcomes and cannot be deployed or estimate game gains.',
        gate='If >=8 of 16 legal including >=5 lateral, test acquisition from demonstrations '
        'of recoverable faults in a separate experiment with legal controls and transfer. '
        'Otherwise prioritize motor discovery beyond this teacher.'))


def report():
    p = T.check()
    tasks = sorted(sum(p['jobs'],[]),key=lambda a:a['i'])
    rows = [_read(T.path(i)) for i in range(len(tasks))]
    for t,r in zip(tasks,rows,strict=True):
        assert r['i']==t['i'] and r['protocol']==_hash(PLAN) and r['case']==t['case']
        assert r['prefix']==digest_json(_read(Path(t['case']['origin']))['points'][t['case']['point']]['actions'][:t['t']])
    groups = {k:T.stats([v for v in rows if v['case']['exposure']==k]) for k in ('compact','lateral')}
    overall = T.stats(rows)
    out = dict(all=overall,groups=groups,cpu=sum(r['cpu'] for r in rows),
               advance=overall['save']>=8 and groups['lateral']['save']>=5)
    print(out)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=out,files=[_hash(T.path(i)) for i in range(len(rows))]))


if __name__=='__main__':
    cmd = sys.argv[1]
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,material=material):
        globals()[cmd]() if cmd in ('design','report') else T.run(int(cmd))
