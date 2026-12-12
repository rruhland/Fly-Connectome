"""Complete TT926, reporting and withholding credit on any unequal incoming hash."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt926_left_retention as R
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt927_left_exact')
PLAN = ROOT/'protocol.json'
G,O = R.G,R.O
strict = O.branch
def original(i):
    return ROOT.parent/'tt926_left_retention'/f'pair-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(R.PLAN)
    done = sorted(R.ROOT.glob('pair-*.json.gz'))
    files = [Path(__file__),Path(__file__).with_name('tt927_left_audit.py'),
             ROOT.parent/'tt927_left_audit/protocol.json',R.PLAN,Path(R.__file__),*done]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(completed=[str(f) for f in done],
        reason='TT926 stopped at the first post-action arrival mismatch. '
        'Keep earlier records and every case. Require exact original '
        'arrival on factual action. Check both new command tapes against '
        'their own live receipt, require equal original and new contact '
        'and separation. Initial wrapper rejected a tuple/list mismatch '
        'and anticipated smaller spin differences. Compare digests. '
        'Withhold paired credit for all nonidentical bounces after '
        'the decision. Preserve learning on actual branch awards. Report '
        'all decisions, score advantages on equal arrival hashes only.')
    _write(PLAN,p)


def path(i):
    f = original(i)
    return f if str(f) in _read(PLAN)['completed'] else ROOT/f.name


def reissue(c,state,tape):
    a = R.S.M.WORLD[0][0]
    d = a.point_placements()['delivered'][c['leg']]
    h = R.W.A.receipts.arrival(a.events,d)
    differences = {}
    if h!=c['arrival']:
        pt = _read(G.path(c['parent']))['point']
        src = pt['placements']['delivered'][c['leg']]
        x,y = src['near_bounce'],d['near_bounce']
        assert R.digest_json(src['far_contact'])==R.digest_json(d['far_contact']) and x['step']>c['t']
        assert R.W.A.receipts.arrival(a.events,src)==c['arrival']
        differences = {k:float(np.max(np.abs(np.subtract(x[k],y[k])))) for k in x if R.digest_json(x[k])!=R.digest_json(y[k])}
        print('receipt',c['parent'],c['leg'],x['step'],c['t'],differences,flush=True)
        assert differences and set(differences)<=set(('spin','velocity','ball','location'))
    return dict(strict(dict(c,arrival=h),state,tape),arrival=h,differences=differences)


def report():
    with patch.multiple(R,ROOT=ROOT,path=path):
        R.report()
    p = _read(PLAN)
    f = ROOT/'summary.json'
    z = _read(f)
    removed = []
    for i,r in enumerate(z['rows']):
        c = r['case']
        rows = _read(path(c['parent']))['rows']
        rec = next(q for q in rows if q['case']==c)
        for wing,v in enumerate(rec['records']):
            h = v['replay'].get('arrival',c['arrival'])
            if h!=c['arrival']:
                assert wing!=int(r['route']['use'])
                removed.append(dict(index=i,wing=wing,new=h,diff=v['replay']['differences']))
    excluded = {r['index'] for r in removed}
    keep = [i for i in range(len(z['rows'])) if i not in excluded]
    stats = {}
    for role,v in z['results'].items():
        paid = [q[1] for q in v['outcomes']]
        stats[role] = dict(total=sum(paid[i] for i in keep),
            first=sum(paid[i] for i in keep if z['rows'][i]['case']['parent']<6))
    a = stats['carry']
    opening = sum(z['rows'][i]['case']['leg']==0 and z['rows'][i]['legal'][0] and
                  not z['rows'][i]['case']['paid'] for i in keep)
    gate = (a['first']>stats['cold']['first'] and not opening and
            a['total']>=max(stats[k]['total'] for k in ('ordinary','cold'))+2)
    result = dict(protocol=_hash(PLAN),table=_hash(f),removed=removed,matched=len(keep),stats=stats,
        transfer=gate,online=a['total']>stats['locked']['total'],
        both=a['total']>max(stats[k]['total'] for k in ('wins','faults')))
    print(result)
    _write(ROOT/'matched.json',result)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with patch.object(O,'branch',reissue),patch.object(R,'path',path):
        R.run(2)
    report()


if __name__=='__main__':
    globals()[sys.argv[1]]()
