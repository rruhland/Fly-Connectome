"""Counterfactual once-per-game coaching of early faults after TT872 primary lock."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt872_fresh_competence as E, tt765_slow_teacher as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

S = T.S
ROOT = Path('artifacts/tt883_one_repair')
PLAN = ROOT/'protocol.json'
AUDIT = E.ROOT/'audit-carry.json'


def material():
    a = _read(AUDIT)
    assert _hash(E.PLAN)==a['protocol']
    rows = []
    for i,v in enumerate(a['result']['files']):
        f = E.path('carry',i)
        assert _hash(f)==v
        g = _read(f)
        assert g['complete'] and not g['donor']
        if g['returns']>=30:
            continue
        pt = g['points'][-1]
        k = len(pt['credit'])-1
        w = pt['windows'][k]
        assert g['returns']==pt['opening_count']+k and not pt['credit'][k]['legal']
        c = dict(origin=str(f),point=len(g['points'])-1,parent=i,leg=k,paid=False,
            before=g['returns'],arrival=T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
        rows.append(dict(onset=w['t'],case=c,history=w['pre']+w['ticks'][:11],
                         first=g['returns']==0,prefix=digest_json(pt['actions'][:w['t']+10])))
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = material()
    assert len(rows)==14 and sum(r['first'] for r in rows)==2
    files = [Path(m.__file__) for m in (T,T.O,T.C,T.C.mentor,E,E.S.match)]
    files += [Path(__file__),T.C.mentor.PLAN,T.C.mentor.BANK,E.PLAN,AUDIT]
    jobs = [[] for _ in range(4)]
    for i in sorted(range(len(rows)),key=lambda v:-rows[v]['onset']):
        r = rows[i]
        min((jobs[n] for n in (0,2,3)),key=lambda q:sum(v['t']+400 for v in q)).append(
             dict(i=i,case=r['case'],t=r['onset']))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},jobs=jobs,
        method='Primary TT872 completed and audited, controls independent. '
        'All 14 starts lost before 30. Use hindsight to dispatch TT476 on '
        'the terminal public cue exactly once. Retain prior native actions '
        'and match arrival, camera, reference and body. Reissue coach suffix '
        'through award. After each successful repair measure TT859 recovery '
        'to 30 or arm fault with no further assistance. Preserve earlier '
        'awards and unpaid serves. Do not credit any of this to a learner.',
        gate='Report every intervention. For distillation seek >=7 repairs, '
        'at least one repaired opening and >=4 additional starts reaching '
        '30 after handing back. Report short recoveries and attempts where '
        'a single save is sufficient separately. No replay tuning.'))


def path(i):
    return ROOT/f'trial-{i:02}.json.gz'


def report():
    rows = material()
    files,records = [],[]
    for i,r in enumerate(rows):
        z = _read(path(i))
        assert z['case']==r['case'] and z['protocol']==_hash(PLAN)
        assert z['history'][:15]==r['history'][:15]
        assert digest_json(z['tape'])==z['replay']['commands']
        files.append(_hash(path(i)))
        records.append(z)
    hits = [v['i'] for v in records if v['replay']['legal']]
    saved = [i for i in hits if rows[i]['first']]
    print(hits,saved)
    _write(ROOT/'repairs.json',dict(protocol=_hash(PLAN),files=files,hits=hits,openings=saved,
                                  cpu=sum(r['cpu'] for r in records)))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,path=path,material=material):
        globals()[arg]() if arg in ('design','report') else T.run(int(arg))
