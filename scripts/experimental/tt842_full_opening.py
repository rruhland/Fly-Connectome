"""Is changing the entire preparation necessary for the immediate failures?"""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt841_opening_coach as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T = M.T
ROOT = Path('artifacts/tt842_full_opening')
PLAN = ROOT/'protocol.json'


def material():
    rows = []
    for c in sum(_read(M.PLAN)['jobs'],[]):
        p = _read(Path(c['origin']))['points'][c['point']]
        w = p['windows'][c['leg']]
        rows.append(dict(onset=w['t'],case=c,first=c['first'],history=w['pre']+w['ticks'][:11],
            prefix=digest_json(p['actions'][:w['t']+10])))
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(M.ROOT/'summary.json')
    assert not s['advance']
    rows = material()
    files = [Path(__file__),Path(T.__file__),Path(M.__file__),M.PLAN,M.ROOT/'summary.json',
             T.C.mentor.PLAN,T.C.mentor.BANK,Path(T.C.mentor.__file__)]
    tasks = []
    for i,v in enumerate(rows):
        c = v['case']
        assert _hash(M.path(c))==s['files'][i]
        files.extend([M.path(c),Path(c['origin'])])
        tasks.append(dict(i=i,t=v['onset'],case=c))
    _write(PLAN,dict(jobs=[[],[],[],tasks],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT841 same paired openings but teacher starts at original cue, '
        'six ticks before the late handoff indexed by case.cut. TT765 public '
        'history and independent signed suffix verification. Diagnostic historical '
        'shots only. The actual alert is only known later. No deployment.',
        gate='Need >=2/3 rescues including one of two TT811 immediate faults '
        'and <=1 lost win. Otherwise test feasibility outside the teacher.'))


def report():
    p = T.check()
    rows = [_read(T.path(i)) for i in range(len(p['jobs'][3]))]
    for i,r in enumerate(rows):
        assert r['protocol']==_hash(PLAN) and r['case']==p['jobs'][3][i]['case']
        assert r['replay']['commands']==digest_json(r['tape']) and r['onset']+6==r['case']['cut']
        late = _read(M.path(r['case']))
        assert r['history'][:15]==late['history'][:15]
    s = T.stats(rows)
    ok = s['save']>=2 and s['loss']<=1
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,advance=ok,
        files=[_hash(T.path(i)) for i in range(len(rows))],cpu=sum(v['cpu'] for v in rows)))


if __name__=='__main__':
    cmd = sys.argv[1]
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,material=material):
        globals()[cmd]() if cmd in ('design','report') else T.run(int(cmd))
